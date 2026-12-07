use std::cell::Cell;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr;

const S_OK: i32 = 0;
const E_POINTER: i32 = 0x8000_4003u32 as i32;
const REGDB_E_CLASSNOTREG: i32 = 0x8004_0154u32 as i32;

const ERROR_SUCCESS: u32 = 0;
const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_WINHTTP_CANNOT_CONNECT: u32 = 12029;

const INVALID_SOCKET: usize = usize::MAX;
const SOCKET_ERROR: i32 = -1;

const WSAEACCES: i32 = 10013;
const WSAEFAULT: i32 = 10014;
const WSAEINVAL: i32 = 10022;
const WSAEWOULDBLOCK: i32 = 10035;
const WSAEINPROGRESS: i32 = 10036;
const WSAEALREADY: i32 = 10037;
const WSAENOTSOCK: i32 = 10038;
const WSAEOPNOTSUPP: i32 = 10045;
const WSAEAFNOSUPPORT: i32 = 10047;
const WSAEADDRINUSE: i32 = 10048;
const WSAEADDRNOTAVAIL: i32 = 10049;
const WSAECONNRESET: i32 = 10054;
const WSAENOTCONN: i32 = 10057;
const WSAETIMEDOUT: i32 = 10060;
const WSAECONNREFUSED: i32 = 10061;
const WSAEHOSTUNREACH: i32 = 10065;
const WSAHOST_NOT_FOUND: i32 = 11001;

const CLSID_MM_DEVICE_ENUMERATOR: [u8; 16] = [
    0x95, 0x03, 0xDE, 0xBC, 0x2F, 0xE5, 0x7C, 0x46, 0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E,
];

thread_local! {
    static WSA_LAST_ERROR: Cell<i32> = const { Cell::new(0) };
    static INET_NTOA_BUF: Cell<[u8; 32]> = const { Cell::new([0; 32]) };
}

fn set_wsa_error(err: i32) {
    WSA_LAST_ERROR.with(|c| c.set(err));
    larp_loader::linux::teb::set_last_error(err as u32);
}

fn errno_to_wsa(e: i32) -> i32 {
    match e {
        libc::EACCES => WSAEACCES,
        libc::EFAULT => WSAEFAULT,
        libc::EINVAL => WSAEINVAL,
        libc::EAGAIN => WSAEWOULDBLOCK,
        libc::EINPROGRESS => WSAEINPROGRESS,
        libc::EALREADY => WSAEALREADY,
        libc::EBADF | libc::ENOTSOCK => WSAENOTSOCK,
        libc::EOPNOTSUPP => WSAEOPNOTSUPP,
        libc::EAFNOSUPPORT => WSAEAFNOSUPPORT,
        libc::EADDRINUSE => WSAEADDRINUSE,
        libc::EADDRNOTAVAIL => WSAEADDRNOTAVAIL,
        libc::ECONNRESET => WSAECONNRESET,
        libc::ENOTCONN => WSAENOTCONN,
        libc::ETIMEDOUT => WSAETIMEDOUT,
        libc::ECONNREFUSED => WSAECONNREFUSED,
        libc::EHOSTUNREACH | libc::ENETUNREACH => WSAEHOSTUNREACH,
        _ => WSAEINVAL,
    }
}

fn capture_posix_wsa_error() {
    let e = unsafe { *libc::__errno_location() };
    set_wsa_error(errno_to_wsa(e));
}

fn is_loopback_sockaddr(addr: *const libc::sockaddr, len: i32) -> bool {
    if addr.is_null() || len < 4 {
        return false;
    }
    let family = unsafe { (*addr).sa_family as i32 };
    match family {
        libc::AF_INET => {
            if (len as usize) < std::mem::size_of::<libc::sockaddr_in>() {
                return false;
            }
            let sin = unsafe { &*(addr as *const libc::sockaddr_in) };
            let ip = u32::from_be(sin.sin_addr.s_addr);
            (ip >> 24) == 127 || ip == 0
        }
        libc::AF_INET6 => {
            if (len as usize) < std::mem::size_of::<libc::sockaddr_in6>() {
                return false;
            }
            let sin6 = unsafe { &*(addr as *const libc::sockaddr_in6) };
            let b = sin6.sin6_addr.s6_addr;
            b == [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1] || b == [0; 16]
        }
        _ => false,
    }
}

#[repr(C)]
struct WinWsaData {
    w_version: u16,
    w_high_version: u16,
    i_max_sockets: u16,
    i_max_udp_dg: u16,
    lp_vendor_info: *mut c_char,
    sz_description: [u8; 257],
    sz_system_status: [u8; 129],
}

#[repr(C)]
struct WinFdSet {
    fd_count: u32,
    _pad: u32,
    fd_array: [usize; 64],
}

#[repr(C)]
struct WinTimeval {
    tv_sec: i32,
    tv_usec: i32,
}

#[repr(C)]
struct WinAddrInfo {
    ai_flags: i32,
    ai_family: i32,
    ai_socktype: i32,
    ai_protocol: i32,
    ai_addrlen: usize,
    ai_canonname: *mut c_char,
    ai_addr: *mut libc::sockaddr,
    ai_next: *mut WinAddrInfo,
}

#[repr(C)]
struct WinPollFd {
    fd: usize,
    events: i16,
    revents: i16,
}

fn translate_sol_opt(level: i32, optname: i32) -> Option<(c_int, c_int)> {
    const WIN_SOL_SOCKET: i32 = 0xFFFF;
    if level == WIN_SOL_SOCKET {
        let opt = match optname {
            0x0004 => libc::SO_REUSEADDR,
            0x0008 => libc::SO_KEEPALIVE,
            0x0020 => libc::SO_BROADCAST,
            0x0080 => libc::SO_LINGER,
            0x1001 => libc::SO_SNDBUF,
            0x1002 => libc::SO_RCVBUF,
            0x1005 => libc::SO_SNDTIMEO,
            0x1006 => libc::SO_RCVTIMEO,
            0x1007 => libc::SO_ERROR,
            0x1008 => libc::SO_TYPE,
            _ => return None,
        };
        Some((libc::SOL_SOCKET, opt))
    } else if level == libc::IPPROTO_TCP && optname == 1 {
        Some((libc::IPPROTO_TCP, libc::TCP_NODELAY))
    } else {
        Some((level, optname))
    }
}

unsafe extern "win64" fn wsa_startup(version: u16, data: *mut WinWsaData) -> i32 {
    if !data.is_null() {
        unsafe {
            ptr::write_bytes(data.cast::<u8>(), 0, std::mem::size_of::<WinWsaData>());
            (*data).w_version = version;
            (*data).w_high_version = 0x0202;
        }
    }
    set_wsa_error(0);
    0
}

unsafe extern "win64" fn wsa_cleanup() -> i32 {
    0
}

unsafe extern "win64" fn wsa_get_last_error() -> i32 {
    WSA_LAST_ERROR.with(Cell::get)
}

unsafe extern "win64" fn wsa_set_last_error(err: i32) {
    set_wsa_error(err);
}

unsafe extern "win64" fn ws_socket(af: i32, sock_type: i32, protocol: i32) -> usize {
    let linux_af = match af {
        2 => libc::AF_INET,
        23 => libc::AF_INET6,
        _ => af,
    };
    let fd = unsafe { libc::socket(linux_af, sock_type | libc::SOCK_CLOEXEC, protocol) };
    if fd < 0 {
        capture_posix_wsa_error();
        INVALID_SOCKET
    } else {
        fd as usize
    }
}

unsafe extern "win64" fn ws_closesocket(s: usize) -> i32 {
    if s == INVALID_SOCKET {
        set_wsa_error(WSAENOTSOCK);
        return SOCKET_ERROR;
    }
    if unsafe { libc::close(s as c_int) } < 0 {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        0
    }
}

unsafe extern "win64" fn ws_bind(s: usize, name: *const libc::sockaddr, namelen: i32) -> i32 {
    if !is_loopback_sockaddr(name, namelen) {
        set_wsa_error(WSAEACCES);
        return SOCKET_ERROR;
    }
    if unsafe { libc::bind(s as c_int, name, namelen as libc::socklen_t) } < 0 {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        0
    }
}

unsafe extern "win64" fn ws_listen(s: usize, backlog: i32) -> i32 {
    if unsafe { libc::listen(s as c_int, backlog) } < 0 {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        0
    }
}

unsafe extern "win64" fn ws_accept(
    s: usize,
    addr: *mut libc::sockaddr,
    addrlen: *mut i32,
) -> usize {
    let mut len = if addrlen.is_null() {
        0
    } else {
        unsafe { *addrlen as libc::socklen_t }
    };
    let len_ptr = if addrlen.is_null() {
        ptr::null_mut()
    } else {
        &mut len
    };
    let fd = unsafe { libc::accept(s as c_int, addr, len_ptr) };
    if !addrlen.is_null() {
        unsafe { *addrlen = len as i32 };
    }
    if fd < 0 {
        capture_posix_wsa_error();
        INVALID_SOCKET
    } else {
        fd as usize
    }
}

unsafe extern "win64" fn ws_connect(s: usize, name: *const libc::sockaddr, namelen: i32) -> i32 {
    if !is_loopback_sockaddr(name, namelen) {
        set_wsa_error(WSAEHOSTUNREACH);
        return SOCKET_ERROR;
    }
    if unsafe { libc::connect(s as c_int, name, namelen as libc::socklen_t) } < 0 {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        0
    }
}

unsafe extern "win64" fn ws_send(s: usize, buf: *const c_char, len: i32, flags: i32) -> i32 {
    let r = unsafe {
        libc::send(
            s as c_int,
            buf.cast(),
            len.max(0) as usize,
            flags | libc::MSG_NOSIGNAL,
        )
    };
    if r < 0 {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        r as i32
    }
}

unsafe extern "win64" fn ws_recv(s: usize, buf: *mut c_char, len: i32, flags: i32) -> i32 {
    let r = unsafe { libc::recv(s as c_int, buf.cast(), len.max(0) as usize, flags) };
    if r < 0 {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        r as i32
    }
}

unsafe extern "win64" fn ws_sendto(
    s: usize,
    buf: *const c_char,
    len: i32,
    flags: i32,
    to: *const libc::sockaddr,
    tolen: i32,
) -> i32 {
    if !to.is_null() && !is_loopback_sockaddr(to, tolen) {
        set_wsa_error(WSAEHOSTUNREACH);
        return SOCKET_ERROR;
    }
    let r = unsafe {
        libc::sendto(
            s as c_int,
            buf.cast(),
            len.max(0) as usize,
            flags | libc::MSG_NOSIGNAL,
            to,
            tolen as libc::socklen_t,
        )
    };
    if r < 0 {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        r as i32
    }
}

unsafe extern "win64" fn ws_recvfrom(
    s: usize,
    buf: *mut c_char,
    len: i32,
    flags: i32,
    from: *mut libc::sockaddr,
    fromlen: *mut i32,
) -> i32 {
    let mut flen = if fromlen.is_null() {
        0
    } else {
        unsafe { *fromlen as libc::socklen_t }
    };
    let flen_ptr = if fromlen.is_null() {
        ptr::null_mut()
    } else {
        &mut flen
    };
    let r = unsafe {
        libc::recvfrom(
            s as c_int,
            buf.cast(),
            len.max(0) as usize,
            flags,
            from,
            flen_ptr,
        )
    };
    if !fromlen.is_null() {
        unsafe { *fromlen = flen as i32 };
    }
    if r < 0 {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        r as i32
    }
}

unsafe extern "win64" fn ws_shutdown(s: usize, how: i32) -> i32 {
    if unsafe { libc::shutdown(s as c_int, how) } < 0 {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        0
    }
}

unsafe extern "win64" fn ws_setsockopt(
    s: usize,
    level: i32,
    optname: i32,
    optval: *const c_char,
    optlen: i32,
) -> i32 {
    let Some((lvl, opt)) = translate_sol_opt(level, optname) else {
        return 0;
    };
    if unsafe {
        libc::setsockopt(
            s as c_int,
            lvl,
            opt,
            optval.cast(),
            optlen as libc::socklen_t,
        )
    } < 0
    {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        0
    }
}

unsafe extern "win64" fn ws_getsockopt(
    s: usize,
    level: i32,
    optname: i32,
    optval: *mut c_char,
    optlen: *mut i32,
) -> i32 {
    let Some((lvl, opt)) = translate_sol_opt(level, optname) else {
        return 0;
    };
    let mut len = if optlen.is_null() {
        0
    } else {
        unsafe { *optlen as libc::socklen_t }
    };
    let r = unsafe { libc::getsockopt(s as c_int, lvl, opt, optval.cast(), &mut len) };
    if !optlen.is_null() {
        unsafe { *optlen = len as i32 };
    }
    if r < 0 {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        0
    }
}

unsafe extern "win64" fn ws_ioctlsocket(s: usize, cmd: i32, argp: *mut u32) -> i32 {
    const FIONBIO: i32 = 0x8004_667Eu32 as i32;
    const FIONREAD: i32 = 0x4004_667F;
    if argp.is_null() {
        set_wsa_error(WSAEFAULT);
        return SOCKET_ERROR;
    }
    if cmd == FIONBIO {
        let nonblock = unsafe { *argp } != 0;
        let flags = unsafe { libc::fcntl(s as c_int, libc::F_GETFL, 0) };
        if flags < 0 {
            capture_posix_wsa_error();
            return SOCKET_ERROR;
        }
        let next = if nonblock {
            flags | libc::O_NONBLOCK
        } else {
            flags & !libc::O_NONBLOCK
        };
        if unsafe { libc::fcntl(s as c_int, libc::F_SETFL, next) } < 0 {
            capture_posix_wsa_error();
            return SOCKET_ERROR;
        }
        return 0;
    }
    if cmd == FIONREAD {
        let mut avail: c_int = 0;
        if unsafe { libc::ioctl(s as c_int, libc::FIONREAD, &mut avail) } < 0 {
            capture_posix_wsa_error();
            return SOCKET_ERROR;
        }
        unsafe { *argp = avail.max(0) as u32 };
        return 0;
    }
    0
}

unsafe extern "win64" fn ws_getsockname(
    s: usize,
    name: *mut libc::sockaddr,
    namelen: *mut i32,
) -> i32 {
    let mut len = if namelen.is_null() {
        0
    } else {
        unsafe { *namelen as libc::socklen_t }
    };
    let r = unsafe { libc::getsockname(s as c_int, name, &mut len) };
    if !namelen.is_null() {
        unsafe { *namelen = len as i32 };
    }
    if r < 0 {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        0
    }
}

unsafe extern "win64" fn ws_getpeername(
    s: usize,
    name: *mut libc::sockaddr,
    namelen: *mut i32,
) -> i32 {
    let mut len = if namelen.is_null() {
        0
    } else {
        unsafe { *namelen as libc::socklen_t }
    };
    let r = unsafe { libc::getpeername(s as c_int, name, &mut len) };
    if !namelen.is_null() {
        unsafe { *namelen = len as i32 };
    }
    if r < 0 {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        0
    }
}

unsafe extern "win64" fn ws_select(
    _nfds: i32,
    readfds: *mut WinFdSet,
    writefds: *mut WinFdSet,
    exceptfds: *mut WinFdSet,
    timeout: *const WinTimeval,
) -> i32 {
    let mut max_fd: c_int = -1;
    let mut rset: libc::fd_set = unsafe { std::mem::zeroed() };
    let mut wset: libc::fd_set = unsafe { std::mem::zeroed() };
    let mut eset: libc::fd_set = unsafe { std::mem::zeroed() };

    let populate = |src: *mut WinFdSet, dst: &mut libc::fd_set, max_fd: &mut c_int| -> bool {
        if src.is_null() {
            return false;
        }
        unsafe { libc::FD_ZERO(dst) };
        let count = unsafe { (*src).fd_count }.min(64) as usize;
        for i in 0..count {
            let fd = unsafe { (*src).fd_array[i] as c_int };
            if (0..libc::FD_SETSIZE as c_int).contains(&fd) {
                unsafe { libc::FD_SET(fd, dst) };
                if fd > *max_fd {
                    *max_fd = fd;
                }
            }
        }
        true
    };

    let has_r = populate(readfds, &mut rset, &mut max_fd);
    let has_w = populate(writefds, &mut wset, &mut max_fd);
    let has_e = populate(exceptfds, &mut eset, &mut max_fd);

    let mut tv = libc::timeval {
        tv_sec: 0,
        tv_usec: 0,
    };
    let tv_ptr = if timeout.is_null() {
        ptr::null_mut()
    } else {
        let wt = unsafe { &*timeout };
        tv.tv_sec = wt.tv_sec as libc::time_t;
        tv.tv_usec = wt.tv_usec as libc::suseconds_t;
        &mut tv
    };

    let res = unsafe {
        libc::select(
            max_fd + 1,
            if has_r { &mut rset } else { ptr::null_mut() },
            if has_w { &mut wset } else { ptr::null_mut() },
            if has_e { &mut eset } else { ptr::null_mut() },
            tv_ptr,
        )
    };
    if res < 0 {
        capture_posix_wsa_error();
        return SOCKET_ERROR;
    }

    let writeback = |dst: *mut WinFdSet, src: &libc::fd_set| {
        if dst.is_null() {
            return;
        }
        let count = unsafe { (*dst).fd_count }.min(64) as usize;
        let mut out_idx = 0usize;
        for i in 0..count {
            let sock = unsafe { (*dst).fd_array[i] };
            let fd = sock as c_int;
            if (0..libc::FD_SETSIZE as c_int).contains(&fd) && unsafe { libc::FD_ISSET(fd, src) } {
                unsafe { (*dst).fd_array[out_idx] = sock };
                out_idx += 1;
            }
        }
        unsafe { (*dst).fd_count = out_idx as u32 };
    };
    writeback(readfds, &rset);
    writeback(writefds, &wset);
    writeback(exceptfds, &eset);
    res
}

unsafe extern "win64" fn wsa_fd_is_set(fd: usize, set: *const WinFdSet) -> i32 {
    if set.is_null() {
        return 0;
    }
    let count = unsafe { (*set).fd_count }.min(64) as usize;
    for i in 0..count {
        if unsafe { (*set).fd_array[i] } == fd {
            return 1;
        }
    }
    0
}

unsafe extern "win64" fn wsa_poll(fds: *mut WinPollFd, nfds: u32, timeout: i32) -> i32 {
    if fds.is_null() || nfds == 0 {
        return 0;
    }
    let count = nfds as usize;
    let mut pfds = Vec::with_capacity(count);
    for i in 0..count {
        let wp = unsafe { &*fds.add(i) };
        pfds.push(libc::pollfd {
            fd: wp.fd as c_int,
            events: wp.events,
            revents: 0,
        });
    }
    let r = unsafe { libc::poll(pfds.as_mut_ptr(), nfds as libc::nfds_t, timeout) };
    if r < 0 {
        capture_posix_wsa_error();
        return SOCKET_ERROR;
    }
    for (i, p) in pfds.iter().enumerate() {
        unsafe { (*fds.add(i)).revents = p.revents };
    }
    r
}

unsafe extern "win64" fn ws_htons(v: u16) -> u16 {
    v.to_be()
}

unsafe extern "win64" fn ws_ntohs(v: u16) -> u16 {
    u16::from_be(v)
}

unsafe extern "win64" fn ws_htonl(v: u32) -> u32 {
    v.to_be()
}

unsafe extern "win64" fn ws_ntohl(v: u32) -> u32 {
    u32::from_be(v)
}

unsafe extern "C" {
    fn inet_addr(cp: *const c_char) -> u32;
    fn inet_pton(af: libc::c_int, src: *const c_char, dst: *mut c_void) -> libc::c_int;
    fn inet_ntop(
        af: libc::c_int,
        src: *const c_void,
        dst: *mut c_char,
        size: libc::socklen_t,
    ) -> *const c_char;
}

unsafe extern "win64" fn ws_inet_addr(cp: *const c_char) -> u32 {
    if cp.is_null() {
        return u32::MAX;
    }
    unsafe { inet_addr(cp) }
}

unsafe extern "win64" fn ws_inet_ntoa(in_addr: u32) -> *const c_char {
    let bytes = in_addr.to_ne_bytes();
    let s = format!("{}.{}.{}.{}\0", bytes[0], bytes[1], bytes[2], bytes[3]);
    INET_NTOA_BUF.with(|cell| {
        let mut buf = [0u8; 32];
        let n = s.len().min(31);
        buf[..n].copy_from_slice(&s.as_bytes()[..n]);
        cell.set(buf);
        cell.as_ptr().cast()
    })
}

unsafe extern "win64" fn ws_inet_pton(af: i32, src: *const c_char, dst: *mut c_void) -> i32 {
    let linux_af = if af == 23 { libc::AF_INET6 } else { af };
    unsafe { inet_pton(linux_af, src, dst) }
}

unsafe extern "win64" fn ws_inet_ntop(
    af: i32,
    src: *const c_void,
    dst: *mut c_char,
    size: usize,
) -> *const c_char {
    let linux_af = if af == 23 { libc::AF_INET6 } else { af };
    unsafe { inet_ntop(linux_af, src, dst, size as libc::socklen_t) }
}

unsafe extern "win64" fn ws_gethostname(name: *mut c_char, namelen: i32) -> i32 {
    if name.is_null() || namelen <= 0 {
        set_wsa_error(WSAEFAULT);
        return SOCKET_ERROR;
    }
    if unsafe { libc::gethostname(name, namelen as usize) } < 0 {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        0
    }
}

unsafe extern "win64" fn ws_gethostbyname(_name: *const c_char) -> *mut c_void {
    set_wsa_error(WSAHOST_NOT_FOUND);
    ptr::null_mut()
}

unsafe extern "win64" fn ws_gethostbyaddr(
    _addr: *const c_char,
    _len: i32,
    _kind: i32,
) -> *mut c_void {
    set_wsa_error(WSAHOST_NOT_FOUND);
    ptr::null_mut()
}

unsafe extern "win64" fn ws_getaddrinfo(
    node: *const c_char,
    service: *const c_char,
    _hints: *const WinAddrInfo,
    res: *mut *mut WinAddrInfo,
) -> i32 {
    if res.is_null() {
        return WSAEFAULT;
    }
    unsafe { *res = ptr::null_mut() };
    let host = if node.is_null() {
        "127.0.0.1"
    } else {
        unsafe { CStr::from_ptr(node) }.to_str().unwrap_or("")
    };
    if host != "localhost" && host != "127.0.0.1" && host != "::1" && !host.is_empty() {
        set_wsa_error(WSAHOST_NOT_FOUND);
        return WSAHOST_NOT_FOUND;
    }
    let port: u16 = if service.is_null() {
        0
    } else {
        unsafe { CStr::from_ptr(service) }
            .to_str()
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0)
    };
    let sin = Box::new(libc::sockaddr_in {
        sin_family: libc::AF_INET as u16,
        sin_port: port.to_be(),
        sin_addr: libc::in_addr {
            s_addr: u32::from_be_bytes([127, 0, 0, 1]).to_be(),
        },
        sin_zero: [0; 8],
    });
    let ai = Box::new(WinAddrInfo {
        ai_flags: 0,
        ai_family: libc::AF_INET,
        ai_socktype: libc::SOCK_STREAM,
        ai_protocol: libc::IPPROTO_TCP,
        ai_addrlen: std::mem::size_of::<libc::sockaddr_in>(),
        ai_canonname: ptr::null_mut(),
        ai_addr: Box::into_raw(sin).cast(),
        ai_next: ptr::null_mut(),
    });
    unsafe { *res = Box::into_raw(ai) };
    0
}

unsafe extern "win64" fn ws_freeaddrinfo(mut ai: *mut WinAddrInfo) {
    while !ai.is_null() {
        let cur = unsafe { Box::from_raw(ai) };
        if !cur.ai_addr.is_null() {
            drop(unsafe { Box::from_raw(cur.ai_addr as *mut libc::sockaddr_in) });
        }
        ai = cur.ai_next;
    }
}

unsafe extern "win64" fn ws_fail_host_not_found() -> i32 {
    set_wsa_error(WSAHOST_NOT_FOUND);
    WSAHOST_NOT_FOUND
}

unsafe extern "win64" fn ws_fail_socket_error() -> i32 {
    set_wsa_error(WSAEHOSTUNREACH);
    SOCKET_ERROR
}

unsafe extern "win64" fn ws_fail_null() -> *mut c_void {
    set_wsa_error(WSAHOST_NOT_FOUND);
    ptr::null_mut()
}

unsafe extern "win64" fn winhttp_open(
    _agent: *const u16,
    _access_type: u32,
    _proxy: *const u16,
    _proxy_bypass: *const u16,
    _flags: u32,
) -> *mut c_void {
    0x0000_5101usize as *mut c_void
}

unsafe extern "win64" fn winhttp_close_handle(_handle: *mut c_void) -> i32 {
    1
}

unsafe extern "win64" fn winhttp_connect(
    _session: *mut c_void,
    _server: *const u16,
    _port: u16,
    _reserved: u32,
) -> *mut c_void {
    larp_loader::linux::teb::set_last_error(ERROR_WINHTTP_CANNOT_CONNECT);
    ptr::null_mut()
}

unsafe extern "win64" fn winhttp_open_request(
    _connect: *mut c_void,
    _verb: *const u16,
    _object: *const u16,
    _version: *const u16,
    _referrer: *const u16,
    _accept_types: *const *const u16,
    _flags: u32,
) -> *mut c_void {
    larp_loader::linux::teb::set_last_error(ERROR_WINHTTP_CANNOT_CONNECT);
    ptr::null_mut()
}

unsafe extern "win64" fn winhttp_set_option(
    _handle: *mut c_void,
    _option: u32,
    _buffer: *const c_void,
    _len: u32,
) -> i32 {
    1
}

unsafe extern "win64" fn winhttp_set_timeouts(
    _handle: *mut c_void,
    _resolve: i32,
    _connect: i32,
    _send: i32,
    _receive: i32,
) -> i32 {
    1
}

unsafe extern "win64" fn winhttp_set_status_callback(
    _handle: *mut c_void,
    _cb: *mut c_void,
    _flags: u32,
    _reserved: usize,
) -> *mut c_void {
    ptr::null_mut()
}

unsafe extern "win64" fn winhttp_fail_bool() -> i32 {
    larp_loader::linux::teb::set_last_error(ERROR_WINHTTP_CANNOT_CONNECT);
    0
}

unsafe extern "win64" fn bcrypt_open_algorithm_provider(
    ph_alg: *mut *mut c_void,
    _alg_id: *const u16,
    _impl: *const u16,
    _flags: u32,
) -> i32 {
    if !ph_alg.is_null() {
        unsafe { *ph_alg = 0x0000_6101usize as *mut c_void };
    }
    0
}

unsafe extern "win64" fn bcrypt_close_algorithm_provider(_h_alg: *mut c_void, _flags: u32) -> i32 {
    0
}

unsafe extern "win64" fn bcrypt_gen_random(
    _h_alg: *mut c_void,
    pb_buf: *mut u8,
    cb_buf: u32,
    _flags: u32,
) -> i32 {
    if pb_buf.is_null() || cb_buf == 0 {
        return 0;
    }
    let mut done = 0usize;
    let total = cb_buf as usize;
    while done < total {
        let n = unsafe { libc::getrandom(pb_buf.add(done).cast(), total - done, 0) };
        if n <= 0 {
            let e = unsafe { *libc::__errno_location() };
            if e == libc::EINTR {
                continue;
            }
            return 0xC000_0001u32 as i32;
        }
        done += n as usize;
    }
    0
}

unsafe extern "win64" fn bcrypt_stub_ok() -> i32 {
    0
}

unsafe extern "win64" fn cert_open_system_store_w(_prov: usize, _proto: *const u16) -> *mut c_void {
    larp_loader::linux::teb::set_last_error(ERROR_NOT_SUPPORTED);
    ptr::null_mut()
}

unsafe extern "win64" fn cert_close_store(_store: *mut c_void, _flags: u32) -> i32 {
    1
}

unsafe extern "win64" fn cert_find_null() -> *mut c_void {
    larp_loader::linux::teb::set_last_error(ERROR_NOT_SUPPORTED);
    ptr::null_mut()
}

unsafe extern "win64" fn cert_free_noop(_ptr: *mut c_void) {}

unsafe extern "win64" fn cert_free_context(_ptr: *mut c_void) -> i32 {
    1
}

unsafe extern "win64" fn crypt_string_to_binary_w() -> i32 {
    larp_loader::linux::teb::set_last_error(ERROR_NOT_SUPPORTED);
    0
}

unsafe extern "win64" fn event_register(
    _provider_id: *const [u8; 16],
    _enable_cb: *const c_void,
    _cb_ctx: *mut c_void,
    reg_handle: *mut u64,
) -> u32 {
    if !reg_handle.is_null() {
        unsafe { *reg_handle = 1 };
    }
    ERROR_SUCCESS
}

unsafe extern "win64" fn event_unregister(_reg_handle: u64) -> u32 {
    ERROR_SUCCESS
}

unsafe extern "win64" fn event_ok() -> u32 {
    ERROR_SUCCESS
}

unsafe extern "win64" fn trace_zero_u64() -> u64 {
    0
}

unsafe extern "win64" fn trace_zero_u8() -> u8 {
    0
}

unsafe extern "win64" fn reg_close_key(_hkey: usize) -> i32 {
    ERROR_SUCCESS as i32
}

unsafe extern "win64" fn reg_not_found() -> i32 {
    ERROR_FILE_NOT_FOUND as i32
}

unsafe extern "win64" fn co_initialize_ex(_reserved: *mut c_void, _co_init: u32) -> i32 {
    S_OK
}

unsafe extern "win64" fn co_uninitialize() {}

unsafe extern "win64" fn co_task_mem_alloc(cb: usize) -> *mut c_void {
    unsafe { libc::malloc(cb.max(1)) }
}

unsafe extern "win64" fn co_task_mem_free(pv: *mut c_void) {
    if !pv.is_null() {
        unsafe { libc::free(pv) };
    }
}

unsafe extern "win64" fn co_task_mem_realloc(pv: *mut c_void, cb: usize) -> *mut c_void {
    unsafe { libc::realloc(pv, cb.max(1)) }
}

unsafe extern "win64" fn co_create_guid(pguid: *mut [u8; 16]) -> i32 {
    if pguid.is_null() {
        return E_POINTER;
    }
    let mut bytes = [0u8; 16];
    let _ = unsafe { libc::getrandom(bytes.as_mut_ptr().cast(), 16, 0) };
    bytes[7] = (bytes[7] & 0x0F) | 0x40;
    bytes[8] = (bytes[8] & 0x3F) | 0x80;
    unsafe { *pguid = bytes };
    S_OK
}

unsafe extern "win64" fn string_from_guid2(
    rguid: *const [u8; 16],
    lpsz: *mut u16,
    cch_max: i32,
) -> i32 {
    if rguid.is_null() || lpsz.is_null() || cch_max < 39 {
        return 0;
    }
    let b = unsafe { *rguid };
    let d1 = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let d2 = u16::from_le_bytes([b[4], b[5]]);
    let d3 = u16::from_le_bytes([b[6], b[7]]);
    let s = format!(
        "{{{:08X}-{:04X}-{:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}\0",
        d1, d2, d3, b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]
    );
    let utf16: Vec<u16> = s.encode_utf16().collect();
    unsafe { ptr::copy_nonoverlapping(utf16.as_ptr(), lpsz, utf16.len()) };
    utf16.len() as i32
}

unsafe extern "win64" fn prop_variant_clear(pvar: *mut c_void) -> i32 {
    if pvar.is_null() {
        return S_OK;
    }
    let vt = unsafe { *(pvar as *const u16) };
    if vt == 31 || vt == 8 {
        let str_ptr = unsafe { *((pvar as *const u8).add(8) as *const *mut c_void) };
        if !str_ptr.is_null() {
            unsafe { libc::free(str_ptr) };
        }
    }
    unsafe { ptr::write_bytes(pvar.cast::<u8>(), 0, 24) };
    S_OK
}

unsafe extern "win64" fn co_create_instance(
    rclsid: *const [u8; 16],
    _p_unk_outer: *mut c_void,
    _dw_cls_context: u32,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if !rclsid.is_null() && unsafe { *rclsid } == CLSID_MM_DEVICE_ENUMERATOR {
        return unsafe { crate::audio_media::create_mm_device_enumerator(riid, ppv) };
    }
    unsafe { *ppv = ptr::null_mut() };
    REGDB_E_CLASSNOTREG
}

pub fn resolve_com(name: &str) -> Option<usize> {
    let addr = match name {
        "CoInitializeEx" | "CoInitialize" => co_initialize_ex as *const () as usize,
        "CoUninitialize" => co_uninitialize as *const () as usize,
        "CoTaskMemAlloc" => co_task_mem_alloc as *const () as usize,
        "CoTaskMemFree" => co_task_mem_free as *const () as usize,
        "CoTaskMemRealloc" => co_task_mem_realloc as *const () as usize,
        "CoCreateGuid" => co_create_guid as *const () as usize,
        "StringFromGUID2" => string_from_guid2 as *const () as usize,
        "PropVariantClear" => prop_variant_clear as *const () as usize,
        "CoCreateInstance" => co_create_instance as *const () as usize,
        _ => return None,
    };
    Some(addr)
}

fn resolve_ws2(symbol: &larp_pe::ImportSymbol) -> Option<usize> {
    match symbol {
        larp_pe::ImportSymbol::Ordinal(ord) => match ord {
            1 => Some(ws_accept as *const () as usize),
            2 => Some(ws_bind as *const () as usize),
            3 => Some(ws_closesocket as *const () as usize),
            4 => Some(ws_connect as *const () as usize),
            5 => Some(ws_getpeername as *const () as usize),
            6 => Some(ws_getsockname as *const () as usize),
            7 => Some(ws_getsockopt as *const () as usize),
            8 => Some(ws_htonl as *const () as usize),
            9 => Some(ws_htons as *const () as usize),
            10 => Some(ws_inet_addr as *const () as usize),
            11 => Some(ws_inet_ntoa as *const () as usize),
            12 => Some(ws_ioctlsocket as *const () as usize),
            13 => Some(ws_listen as *const () as usize),
            14 => Some(ws_ntohl as *const () as usize),
            15 => Some(ws_ntohs as *const () as usize),
            16 => Some(ws_recv as *const () as usize),
            17 => Some(ws_recvfrom as *const () as usize),
            18 => Some(ws_select as *const () as usize),
            19 => Some(ws_send as *const () as usize),
            20 => Some(ws_sendto as *const () as usize),
            21 => Some(ws_setsockopt as *const () as usize),
            22 => Some(ws_shutdown as *const () as usize),
            23 => Some(ws_socket as *const () as usize),
            52 => Some(ws_gethostbyname as *const () as usize),
            57 => Some(ws_gethostname as *const () as usize),
            111 => Some(wsa_get_last_error as *const () as usize),
            112 => Some(wsa_set_last_error as *const () as usize),
            115 => Some(wsa_startup as *const () as usize),
            116 => Some(wsa_cleanup as *const () as usize),
            151 => Some(wsa_fd_is_set as *const () as usize),
            _ => None,
        },
        larp_pe::ImportSymbol::Name { name, .. } => match name.as_str() {
            "accept" => Some(ws_accept as *const () as usize),
            "bind" => Some(ws_bind as *const () as usize),
            "closesocket" => Some(ws_closesocket as *const () as usize),
            "connect" => Some(ws_connect as *const () as usize),
            "getpeername" => Some(ws_getpeername as *const () as usize),
            "getsockname" => Some(ws_getsockname as *const () as usize),
            "getsockopt" => Some(ws_getsockopt as *const () as usize),
            "htonl" => Some(ws_htonl as *const () as usize),
            "htons" => Some(ws_htons as *const () as usize),
            "inet_addr" => Some(ws_inet_addr as *const () as usize),
            "inet_ntoa" => Some(ws_inet_ntoa as *const () as usize),
            "inet_pton" => Some(ws_inet_pton as *const () as usize),
            "inet_ntop" => Some(ws_inet_ntop as *const () as usize),
            "ioctlsocket" => Some(ws_ioctlsocket as *const () as usize),
            "listen" => Some(ws_listen as *const () as usize),
            "ntohl" => Some(ws_ntohl as *const () as usize),
            "ntohs" => Some(ws_ntohs as *const () as usize),
            "recv" => Some(ws_recv as *const () as usize),
            "recvfrom" => Some(ws_recvfrom as *const () as usize),
            "select" => Some(ws_select as *const () as usize),
            "send" => Some(ws_send as *const () as usize),
            "sendto" => Some(ws_sendto as *const () as usize),
            "setsockopt" => Some(ws_setsockopt as *const () as usize),
            "shutdown" => Some(ws_shutdown as *const () as usize),
            "socket" => Some(ws_socket as *const () as usize),
            "gethostbyname" => Some(ws_gethostbyname as *const () as usize),
            "gethostbyaddr" => Some(ws_gethostbyaddr as *const () as usize),
            "gethostname" => Some(ws_gethostname as *const () as usize),
            "getaddrinfo" => Some(ws_getaddrinfo as *const () as usize),
            "freeaddrinfo" | "FreeAddrInfoW" => Some(ws_freeaddrinfo as *const () as usize),
            "WSAGetLastError" => Some(wsa_get_last_error as *const () as usize),
            "WSASetLastError" => Some(wsa_set_last_error as *const () as usize),
            "WSAStartup" => Some(wsa_startup as *const () as usize),
            "WSACleanup" => Some(wsa_cleanup as *const () as usize),
            "__WSAFDIsSet" => Some(wsa_fd_is_set as *const () as usize),
            "WSAPoll" => Some(wsa_poll as *const () as usize),
            "GetAddrInfoExA" | "GetAddrInfoExW" | "GetAddrInfoW" | "GetNameInfoW"
            | "getnameinfo" => Some(ws_fail_host_not_found as *const () as usize),
            "WSAAsyncGetHostByAddr" | "WSAAsyncGetHostByName" => {
                Some(ws_fail_null as *const () as usize)
            }
            "WSAConnect" | "WSAConnectByList" | "WSAConnectByNameA" | "WSAConnectByNameW"
            | "WSAIoctl" | "WSAJoinLeaf" | "WSASendMsg" | "WSASendTo" => {
                Some(ws_fail_socket_error as *const () as usize)
            }
            _ => None,
        },
    }
}

pub fn resolve(dll: &str, symbol: &larp_pe::ImportSymbol) -> Option<usize> {
    let stem = dll.strip_suffix(".dll").unwrap_or(dll);
    if stem == "ws2_32" {
        return resolve_ws2(symbol);
    }
    let name = match symbol {
        larp_pe::ImportSymbol::Name { name, .. } => name.as_str(),
        larp_pe::ImportSymbol::Ordinal(_) => return None,
    };
    let addr = match stem {
        "winhttp" => match name {
            "WinHttpOpen" => winhttp_open as *const () as usize,
            "WinHttpCloseHandle" => winhttp_close_handle as *const () as usize,
            "WinHttpConnect" => winhttp_connect as *const () as usize,
            "WinHttpOpenRequest" => winhttp_open_request as *const () as usize,
            "WinHttpSetOption" => winhttp_set_option as *const () as usize,
            "WinHttpSetTimeouts" => winhttp_set_timeouts as *const () as usize,
            "WinHttpSetStatusCallback" => winhttp_set_status_callback as *const () as usize,
            "WinHttpAddRequestHeaders"
            | "WinHttpCrackUrl"
            | "WinHttpQueryDataAvailable"
            | "WinHttpQueryHeaders"
            | "WinHttpQueryOption"
            | "WinHttpReadData"
            | "WinHttpReceiveResponse"
            | "WinHttpSendRequest"
            | "WinHttpWriteData" => winhttp_fail_bool as *const () as usize,
            _ => return None,
        },
        "bcrypt" => match name {
            "BCryptOpenAlgorithmProvider" => bcrypt_open_algorithm_provider as *const () as usize,
            "BCryptCloseAlgorithmProvider" => bcrypt_close_algorithm_provider as *const () as usize,
            "BCryptGenRandom" => bcrypt_gen_random as *const () as usize,
            "BCryptGetProperty"
            | "BCryptCreateHash"
            | "BCryptHashData"
            | "BCryptFinishHash"
            | "BCryptDestroyHash"
            | "BCryptDeriveKeyPBKDF2" => bcrypt_stub_ok as *const () as usize,
            _ => return None,
        },
        "crypt32" => match name {
            "CertOpenSystemStoreW" | "CertOpenStore" => {
                cert_open_system_store_w as *const () as usize
            }
            "CertCloseStore" => cert_close_store as *const () as usize,
            "CertFindChainInStore" | "CertFindCertificateInStore" => {
                cert_find_null as *const () as usize
            }
            "CertFreeCertificateChain" => cert_free_noop as *const () as usize,
            "CertFreeCertificateContext" => cert_free_context as *const () as usize,
            "CryptStringToBinaryW" => crypt_string_to_binary_w as *const () as usize,
            _ => return None,
        },
        "advapi32" => match name {
            "EventRegister" => event_register as *const () as usize,
            "EventUnregister" => event_unregister as *const () as usize,
            "EventSetInformation"
            | "EventWriteTransfer"
            | "EventWrite"
            | "EventWriteString"
            | "RegisterTraceGuidsW"
            | "TraceMessage"
            | "UnregisterTraceGuids" => event_ok as *const () as usize,
            "GetTraceEnableFlags" => event_ok as *const () as usize,
            "GetTraceEnableLevel" => trace_zero_u8 as *const () as usize,
            "GetTraceLoggerHandle" => trace_zero_u64 as *const () as usize,
            "RegCloseKey" => reg_close_key as *const () as usize,
            "RegOpenKeyExW" | "RegOpenKeyW" | "RegOpenKeyExA" | "RegQueryValueExW"
            | "RegQueryValueExA" | "RegCreateKeyExW" | "RegSetValueExW" | "RegGetValueW" => {
                reg_not_found as *const () as usize
            }
            _ => return None,
        },
        _ => return None,
    };
    Some(addr)
}
