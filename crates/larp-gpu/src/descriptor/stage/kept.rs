#[allow(unused_imports)]
use super::*;

/// A kept view: a record's staged view, the one all threads name.
pub(crate) struct Kept {
    pub(super) staged: Staged,
    pub(super) view: View,
    /// The record's words (generation above, `i` below).
    pub(super) key: u64,
    /// The addresses whose changes the view is made again for ([`range`]).
    pub(super) range: Option<(u64, u64)>,
    /// [`SEQ`] when its making began: every change up to it was there for
    /// the making to see.
    pub(super) stamp: u64,
    /// Kept by address ([`SHARED`]): a change told since its making met
    /// `range` ([`changed`], which finds the view in [`RANGED_PLACED`]). It
    /// answers no more.
    pub(super) met: AtomicBool,
    /// Of a buffer view: the host copy it reads, resolved at its making
    /// after `stamp` was taken. It stands while the view answers. It holds
    /// the copy no longer than `staged` holds the copy's buffer (a window
    /// outside buffers goes only when nothing holds either,
    /// `crate::shadow::let_go_idle`).
    pub(super) resolved: Option<Resolved>,
    /// Of a texture view: what a use of it finds it to be
    /// (`super::host::TextureUse`), found at its making after `stamp` was
    /// taken and after its host view was made. It stands while the view
    /// answers: each event that makes it another (`TextureUse` names them)
    /// makes the view again. It holds the host
    /// copy whose texture `staged` holds already, and no more: a view whose
    /// host side has a twin (an unordered view of a depth texture, whose
    /// host view is of the twin) keeps none, and its uses find it again.
    pub(super) texture: Option<super::super::host::TextureUse>,
    /// Kept by address: the frame of its last use plus one.
    pub(super) used: AtomicU64,
}

/// The kept views of table entries, by the entry's index, in pages made at
/// their first use.
#[derive(Default)]
pub(super) struct Entry {
    /// The record words it answers and its slot: the generation (with
    /// [`TEXTURE`] for what it views) above, the heap slot below; 0 none.
    pub(super) key: AtomicU64,
    /// The frame of its last use plus one (written at most once a frame,
    /// [`touch`]); 0: it holds no view.
    pub(super) used: AtomicU64,
    /// Its kept view, made and let go under this lock.
    pub(super) kept: Mutex<Option<Arc<Kept>>>,
    /// Where `kept` is, for a bind to read with no lock ([`kept_answering`]):
    /// stored before the key that names its slot, and cleared or replaced
    /// before the view is let go ([`retire`]); null none.
    pub(super) view: AtomicPtr<Kept>,
    /// Of an entry of [`PLACED_TABLE`]: the generation it is given out at
    /// (0: never given), moved when it ends ([`left`]).
    pub(super) generation: AtomicU32,
}
pub(super) const PAGE: usize = 1 << 12;
pub(super) const PAGES: usize = 1 << 10;

/// Entries by index, in pages made at their first use.
pub(super) struct Table(pub(super) [OnceLock<Box<[Entry]>>; PAGES]);

impl Table {
    /// Entry `i`, its page made now if it is not yet; none past the table.
    pub(super) fn entry(&self, i: u32) -> Option<&Entry> {
        let page = self.0.get(i as usize / PAGE)?.get_or_init(|| (0..PAGE).map(|_| Entry::default()).collect());
        page.get(i as usize % PAGE)
    }

    /// Entry `i`, if its page is made.
    pub(super) fn made(&self, i: u32) -> Option<&Entry> {
        self.0.get(i as usize / PAGE)?.get()?.get(i as usize % PAGE)
    }
}

pub(super) static TABLE: Table = Table([const { OnceLock::new() }; PAGES]);
/// The entries of the views of placed memory whose end is told (shader
/// views of placed textures and of mip handles, views of the pieces of
/// streamed buffers), by the number their records carry ([`named`]).
pub(super) static PLACED_TABLE: Table = Table([const { OnceLock::new() }; PAGES]);
/// The flag of [`Entry::key`] in the generation's kind bits (0 for a
/// table entry): the view is of a texture.
pub(super) const TEXTURE: u32 = 1 << 31;

/// The table's entry `i`, its page made now if it is not yet; none past the
/// table.
pub(super) fn entry(i: u32) -> Option<&'static Entry> {
    TABLE.entry(i)
}

/// The table's entry `i`, if its page is made.
pub(super) fn entry_made(i: u32) -> Option<&'static Entry> {
    TABLE.made(i)
}

/// Whether the entry key `key` answers for records of `generation`.
pub(super) fn answers(key: u64, generation: u32) -> bool {
    key != 0 && (key >> 32) as u32 & !TEXTURE == generation
}

/// The ranges of the kept views that have one, for [`changed`]: by the
/// view's id (`K`, whose default is its least value) what is kept with it
/// and the range, and by the bit length of the range's size the (start, id)
/// pairs in order, so a change looks in each size only at the starts that
/// can reach it.
pub(super) struct Ranged<K, T> {
    pub(super) by_id: HashMap<K, (T, u64, u64), BuildHasherDefault<KeyHasher>>,
    pub(super) by_start: Vec<BTreeSet<(u64, K)>>,
    /// Per class, the blocks of 2^class bytes a range of the class touches
    /// (two at most: it is shorter than a block), each with the number of
    /// ranges that touch it. A change that touches none of them meets no
    /// range of the class, and the class's starts are not searched for it:
    /// most changes meet nothing, and a search of every class at each was
    /// what a change cost.
    pub(super) near: HashMap<(usize, u64), u32, BuildHasherDefault<KeyHasher>>,
}

impl<K, T> Default for Ranged<K, T> {
    fn default() -> Self {
        Ranged { by_id: HashMap::default(), by_start: Vec::new(), near: HashMap::default() }
    }
}

impl<K: Copy + Ord + std::hash::Hash + Default, T> Ranged<K, T> {
    /// A range of this class is shorter than 2^class bytes.
    pub(super) fn class(from: u64, to: u64) -> usize {
        (u64::BITS - to.saturating_sub(from).max(1).leading_zeros()) as usize
    }

    /// The first and the last of `class`'s blocks that `[from, to)` touches.
    pub(super) fn blocks(class: usize, from: u64, to: u64) -> (u64, u64) {
        let block = |at: u64| at.checked_shr(class as u32).unwrap_or(0);
        (block(from), block(to.saturating_sub(1).max(from)))
    }

    /// What was kept with `id` before, if it had a range.
    pub(super) fn insert(&mut self, id: K, with: T, from: u64, to: u64) -> Option<T> {
        let was = self.remove(id);
        let class = Self::class(from, to);
        if self.by_start.len() <= class {
            self.by_start.resize_with(class + 1, BTreeSet::new);
        }
        self.by_start[class].insert((from, id));
        let (first, last) = Self::blocks(class, from, to);
        for block in first..=last {
            *self.near.entry((class, block)).or_default() += 1;
        }
        self.by_id.insert(id, (with, from, to));
        was
    }

    /// What was kept with `id`, if it had a range.
    pub(super) fn remove(&mut self, id: K) -> Option<T> {
        let (with, from, to) = self.by_id.remove(&id)?;
        let class = Self::class(from, to);
        self.by_start[class].remove(&(from, id));
        let (first, last) = Self::blocks(class, from, to);
        for block in first..=last {
            if let Some(n) = self.near.get_mut(&(class, block)) {
                *n -= 1;
                if *n == 0 {
                    self.near.remove(&(class, block));
                }
            }
        }
        Some(with)
    }

    /// `f` for the ids whose range meets `[start, end)`, with what is kept
    /// with them; the number of ids looked at, and of classes searched.
    pub(super) fn meeting(&self, start: u64, end: u64, mut f: impl FnMut(K, &T)) -> (u64, u64) {
        /// A change over more of a class's blocks than this is not asked
        /// block by block: the class's starts are searched.
        const FEW: u64 = 4;
        let (mut looked, mut searched) = (0, 0);
        for (class, starts) in self.by_start.iter().enumerate() {
            if starts.is_empty() {
                continue;
            }
            // (A range that meets the change shares an address with it, so
            // a block of the class: one counted in `near`.)
            let (first, last) = Self::blocks(class, start, end);
            if last - first < FEW && (first..=last).all(|block| !self.near.contains_key(&(class, block))) {
                continue;
            }
            searched += 1;
            let reach = 1u64.checked_shl(class as u32).map_or(u64::MAX, |b| b - 1);
            for &(_, id) in starts.range((start.saturating_sub(reach), K::default())..(end, K::default())) {
                looked += 1;
                if let Some((with, _, to)) = self.by_id.get(&id)
                    && start < *to
                {
                    f(id, with);
                }
            }
        }
        (looked, searched)
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn len(&self) -> usize {
        self.by_id.len()
    }
}
/// The table's kept views with a range: by entry index, with the generation
/// the view answers.
pub(super) static RANGED: Mutex<Option<Ranged<u32, u32>>> = Mutex::new(None);
/// The same of [`PLACED_TABLE`]'s.
pub(super) static RANGED_ENTRIES: Mutex<Option<Ranged<u32, u32>>> = Mutex::new(None);

/// Which records name which entries of [`PLACED_TABLE`].
#[derive(Default)]
pub(super) struct Named {
    /// By the record's words (generation above, `i` below): the entry and
    /// the generation it was given out at.
    pub(super) by_record: Map<(u32, u32)>,
    /// By the address the view names (a mip handle's value, for a view of
    /// one): the entries given out there, with their records' words.
    pub(super) by_place: std::collections::BTreeMap<u64, Vec<(u32, u64)>>,
    pub(super) free: Vec<u32>,
    /// Entries never given out start here.
    pub(super) next: u32,
}
pub(super) static NAMED: Mutex<Option<Named>> = Mutex::new(None);

/// The entry of [`PLACED_TABLE`] for the record words `key` of a view of
/// what lies at `place` (a placed texture, a mip handle, a piece of a
/// streamed buffer), given now if the record has none: its number and
/// generation. Called at the title's write of the
/// view; none when the table is full.
pub(super) fn named(key: u64, place: u64) -> Option<(u32, u32)> {
    let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
    let named = named.get_or_insert_with(Named::default);
    if let Some(&found) = named.by_record.get(&key) {
        count(N::NamedAgain);
        return Some(found);
    }
    let i = match named.free.pop() {
        Some(i) => i,
        None => {
            let i = named.next;
            PLACED_TABLE.entry(i)?;
            named.next += 1;
            i
        }
    };
    let e = PLACED_TABLE.entry(i)?;
    // (Moved under this lock alone, here and in [`left`]: 1 at the first.)
    let generation = e.generation.load(Acquire).max(1);
    e.generation.store(generation, Release);
    named.by_record.insert(key, (i, generation));
    named.by_place.entry(place).or_default().push((i, key));
    count(N::Named);
    Some((i, generation))
}

/// What lay in `[start, end)` lies there no more (`crate::texevents`: the
/// registry's entries there removed, a mip handle released;
/// `crate::pieces`: a piece released): the entries of [`PLACED_TABLE`]
/// given out for views that begin there end. Their numbers are given
/// out again at another generation, so a record that still carries one
/// finds it ended and names its view by its words ([`take_placed`]). Takes
/// no lock a making holds: the view an entry holds goes at the next
/// [`sweep`], or when the entry's next view is made.
pub(crate) fn left(start: u64, end: u64) {
    let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(named) = named.as_mut() else { return };
    let places: Vec<u64> = named.by_place.range(start..end).map(|(place, _)| *place).collect();
    for place in places {
        for (i, key) in named.by_place.remove(&place).unwrap_or_default() {
            named.by_record.remove(&key);
            if let Some(e) = PLACED_TABLE.made(i) {
                // The generation first: a making that stores its view after
                // this looks at it again and clears what it stored
                // ([`take_entry`]).
                let generation = e.generation.load(Acquire);
                e.generation.store(if generation >= super::super::GENERATIONS { 1 } else { generation + 1 }, Release);
                if e.key.swap(0, AcqRel) != 0 {
                    moved_now();
                }
            }
            named.free.push(i);
            count(N::NamedEnded);
        }
    }
}

/// The kept views of placed memory, in [`SHARDS`] maps by the record's
/// hash. A record's map is locked while its view is made, so it is made
/// once.
pub(super) const SHARDS: usize = 64;
pub(super) type Map<T> = HashMap<u64, T, BuildHasherDefault<KeyHasher>>;
pub(super) static SHARED: [Mutex<Option<Map<Arc<Kept>>>>; SHARDS] = [const { Mutex::new(None) }; SHARDS];
/// The views of [`SHARED`] with a range: by the record's words, with the
/// view. A view is put here and taken out with its map locked, where it is
/// put into and taken out of the map (the map's lock first, then this one;
/// [`changed`] takes this one alone). A view taken out is let go once this
/// lock is let go, after it ended out of its map ([`retire`]).
pub(super) static RANGED_PLACED: Mutex<Option<Ranged<u64, Arc<Kept>>>> = Mutex::new(None);

/// Takes the view kept under record words `key` out of [`RANGED_PLACED`],
/// for the caller to let go. Called with the record's map locked.
pub(super) fn unranged(key: u64) -> Option<Arc<Kept>> {
    RANGED_PLACED.lock().unwrap_or_else(|e| e.into_inner()).as_mut()?.remove(key)
}

/// The map of [`SHARED`] the record `key` is in.
pub(super) fn shard(key: u64) -> &'static Mutex<Option<Map<Arc<Kept>>>> {
    let mut h = KeyHasher::default();
    h.write_u64(key);
    &SHARED[(h.finish() >> 40) as usize % SHARDS]
}

/// Diagnostics: where the memory `[start, end)` of a placed buffer view
/// lies, by whose lifetime it has in the title: 0 the transient pool (a
/// page is used again only once the GPU passed the submission that
/// released it), 1 elsewhere in the graphics heap (`heap`, its runs: the
/// frame heaps, dead at the flip that selects their buffer again, and the
/// pools and record regions beside them, which stay), 2 anywhere else
/// (buffer objects' memory, streamed data).
#[cfg(feature = "diagnostics")]
pub(super) fn memory_class(heap: &[(u64, u64)], (start, end): (u64, u64)) -> usize {
    if crate::regions::in_execute_read(start as usize, (end - start) as usize) {
        0
    } else if within(heap, start, end) {
        1
    } else {
        2
    }
}

/// Whether `[start, end)` lies in one of `runs`.
pub(super) fn within(runs: &[(u64, u64)], start: u64, end: u64) -> bool {
    runs.iter().any(|&(from, to)| start >= from && end <= to)
}

/// What a record's slot is, found with no lookup: its heap slot, whether
/// it views a texture.
#[derive(Clone, Copy)]
pub(crate) struct Quick {
    pub(crate) index: u32,
    pub(crate) texture: bool,
    /// The slot was carried in the record (else the table answered).
    pub(crate) carried: bool,
}

/// The slot of the view record `r` names, if a kept view of the table
/// answers for it or it carries the slot of a view of per-frame memory
/// whose set still has it: one load each. (A bind whose list named the
/// slot already names it so; the first use in a list asks [`take`].)
pub(crate) fn quick(r: &Record) -> Option<Quick> {
    match r.generation >> KIND_SHIFT {
        0 => {
            let key = entry_made(r.i)?.key.load(Acquire);
            let flags = (key >> 32) as u32;
            answers(key, r.generation).then_some(Quick {
                index: key as u32,
                texture: flags & TEXTURE != 0,
                carried: false,
            })
        }
        PLACED | MIP => {
            if r.generation >> KIND_SHIFT == PLACED
                && let Some(c) = carried(r)
            {
                return Some(Quick { index: c.index, texture: false, carried: true });
            }
            let (i, generation) = carried_entry(r)?;
            let key = PLACED_TABLE.made(i)?.key.load(Acquire);
            let flags = (key >> 32) as u32;
            answers(key, generation).then_some(Quick {
                index: key as u32,
                texture: flags & TEXTURE != 0,
                carried: false,
            })
        }
        _ => None,
    }
}

/// A slot carried in a record ([`carry`]).
pub(super) struct Carried {
    pub(super) index: u32,
    pub(super) slot: u32,
    pub(super) serial: u64,
    /// Its view's place in the set (below [`FRAMED_MOST`]).
    pub(super) position: u32,
}

/// The words a record carries for a view of per-frame memory: its staging
/// slot, its set's serial (two words), its place in the set, and a check of
/// them all with the record's own.
pub(super) fn carried_words(r: &Record, c: &Carried) -> [u32; 5] {
    let words = [c.slot, c.serial as u32, (c.serial >> 32) as u32, c.position];
    let mut h = KeyHasher::default();
    h.write_u64(u64::from(r.generation) << 32 | u64::from(r.i));
    h.write_u64(u64::from(words[0]) | u64::from(words[1]) << 32);
    h.write_u64(u64::from(words[2]) | u64::from(words[3]) << 32);
    [words[0], words[1], words[2], words[3], (h.finish() >> 32) as u32 | 1]
}

/// The place a record carries for an entry of [`PLACED_TABLE`] in place of
/// a slot: the words before it are the entry's number and its generation.
/// Above a set's places.
pub(super) const ENTRY: u32 = 0xFFFF_FE00;

/// The words a record carries for entry `i` of [`PLACED_TABLE`] at
/// `generation`, in the form of [`carried_words`].
pub(super) fn entry_words(r: &Record, i: u32, generation: u32) -> [u32; 5] {
    carried_words(r, &Carried { index: 0, slot: i, serial: u64::from(generation), position: ENTRY })
}

/// The entry of [`PLACED_TABLE`] record `r` carries and its generation, if
/// it carries one.
pub(super) fn carried_entry(r: &Record) -> Option<(u32, u32)> {
    let [i, generation, hi, position, check] = r.carried;
    if check == 0 || position != ENTRY || hi != 0 {
        return None;
    }
    (entry_words(r, i, generation)[4] == check).then_some((i, generation))
}

/// The place a record carries for bytes of the fed heap in place of a
/// slot: the words before it are their length and their address.
pub(super) const BYTES: u32 = 0xFFFF_FD00;

/// The words a record carries for a view of the `len` bytes at `at` of the
/// fed heap (`super::host::fed_bytes`), in the form of [`carried_words`].
pub(super) fn bytes_words(r: &Record, at: u64, len: u32) -> [u32; 5] {
    carried_words(r, &Carried { index: 0, slot: len, serial: at, position: BYTES })
}

/// The bytes of the fed heap record `r` carries, their address and length,
/// if it carries any: a list names them by their place in the heap view
/// (`crate::draw`, `larp_shader::emit::BYTES_IN_HEAP`).
pub(crate) fn carried_bytes(r: &Record) -> Option<(u64, u32)> {
    let [len, lo, hi, position, check] = r.carried;
    if check == 0 || position != BYTES {
        return None;
    }
    let at = u64::from(lo) | u64::from(hi) << 32;
    (bytes_words(r, at, len)[4] == check).then_some((at, len))
}

/// The slot record `r` carries, if it carries one whose set has it still.
pub(super) fn carried(r: &Record) -> Option<Carried> {
    let [slot, lo, hi, position, check] = r.carried;
    if check == 0 || position == ENTRY || position == BYTES {
        return None;
    }
    let heap = heap()?;
    let c = Carried {
        index: heap.base.checked_add(slot)?,
        slot,
        serial: u64::from(lo) | u64::from(hi) << 32,
        position,
    };
    if carried_words(r, &c)[4] != check || c.serial == 0 {
        return None;
    }
    (heap.owner.get(slot as usize)?.load(Acquire) == c.serial).then_some(c)
}
