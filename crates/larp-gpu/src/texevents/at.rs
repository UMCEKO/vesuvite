/// Four, by [`super::NEW`] and the others.
pub(super) const EVENTS: usize = 0;
pub(super) const LEFT_HOST_WRITTEN: usize = 4;
pub(super) const LEFT_CREATED: usize = 5;
pub(super) const NO_LAYOUT: usize = 6;
pub(super) const REFUSED: usize = 7;
pub(super) const BYTES_AT_EVENT: usize = 8;
pub(super) const BYTES_AT_DRAIN: usize = 9;
pub(super) const DEFERRED: usize = 10;
/// Reads of an entry (at its event or the drain) with bytes of its
/// shown levels not there, and those bytes.
pub(super) const MISSING_READS: usize = 11;
pub(super) const NOT_DETILED: usize = 12;
pub(super) const DRAINS: usize = 13;
pub(super) const COPIES: usize = 14;
pub(super) const NO_TEXTURE_OTHER: usize = 15;
pub(super) const NO_TEXTURE_NONE: usize = 16;
pub(super) const CLAMPED: usize = 17;
pub(super) const OVERLAPS: usize = 18;
pub(super) const OWN_WRITES: usize = 19;
pub(super) const RELEASES: usize = 20;
pub(super) const UNMAPS: usize = 21;
pub(super) const REMOVED: usize = 22;
pub(super) const OVERLAP_LEFT: usize = 23;
pub(super) const DROPPED: usize = 24;
pub(super) const NULLED: usize = 25;
pub(super) const CHECK_BYTES: usize = 26;
pub(super) const EVENT_US: usize = 27;
pub(super) const DRAIN_US: usize = 28;
pub(super) const CHECK_US: usize = 29;
pub(super) const NO_MEMORY: usize = 30;
/// Records of a mip handle with no texture yet (made null); releases of
/// mip handles.
pub(super) const CREATION_NULL: usize = 34;
pub(super) const HANDLE_RELEASES: usize = 35;
pub(super) const VIDEO_WRITEBACKS: usize = 39;
pub(super) const VIDEO_SAME_SET: usize = 40;
pub(super) const VIDEO_PLANES: usize = 41;
/// Two each: textures placed views show, the title's own objects.
pub(super) const VIDEO_TEXTURES: usize = 42;
pub(super) const VIDEO_BYTES: usize = 44;
pub(super) const VIDEO_LEFT: usize = 46;
pub(super) const VIDEO_NO_TEXTURE: usize = 48;
pub(super) const VIDEO_SKIP_NO_TEXTURES: usize = 49;
pub(super) const VIDEO_SKIP_NOT_PLAYING: usize = 50;
pub(super) const VIDEO_SKIP_SET: usize = 51;
/// Uses of any fed host copy.
pub(super) const SERVED: usize = 52;
pub(super) const VIDEO_US: usize = 53;
pub(super) const VIDEO_CHECKED: usize = 54;
pub(super) const VIDEO_CHANGED: usize = 55;
/// Four each, by `crate::resource::Creation`: texture objects the title
/// fills created, host copies made with an upload.
pub(super) const OBJECT_CREATED: usize = 56;
pub(super) const OBJECT_MADE: usize = 60;
/// Two each, as the video ones.
pub(super) const MADE_TEXTURES: usize = 64;
pub(super) const MADE_BYTES: usize = 66;
pub(super) const MADE_LEFT: usize = 68;
pub(super) const MADE_HOST_WROTE: usize = 70;
pub(super) const UNMAPS_SEEN: usize = 71;
pub(super) const UNMAP_READ: usize = 72;
/// Two: of title-filled textures, of textures the host writes or wrote.
pub(super) const UNMAP_NO_MODE: usize = 73;
pub(super) const UNMAP_NOT_LAST: usize = 75;
pub(super) const UNMAP_HOST: usize = 76;
pub(super) const UNMAP_NOT_EVENTED: usize = 77;
pub(super) const UNMAPS_WRITTEN: usize = 78;
pub(super) const UNMAP_NO_HOST: usize = 79;
/// Two each, as the video ones.
pub(super) const UNMAP_TEXTURES: usize = 80;
pub(super) const UNMAP_BYTES: usize = 82;
pub(super) const UNMAP_LEFT: usize = 84;
pub(super) const OBJECT_CHECKED: usize = 86;
pub(super) const OBJECT_CHANGED: usize = 87;
pub(super) const CHECK_MAPPED: usize = 88;
pub(super) const CHECK_OVER: usize = 89;
pub(super) const UNMAP_KEPT_OPEN: usize = 90;
/// Events a fed host copy missed (no upload memory, not detiled).
pub(super) const EVENT_LOST: usize = 91;
/// Mip handles' textures (`super::handle_shows`): exchanged while no
/// drain had sent them, so waiting behind the handle's entry; made the
/// entry by the drain that sent them (`super::handle_sent`); passed
/// over, never the entry (a later one made it first); makings judged on
/// the entry's texture while one waited.
pub(super) const HANDLE_WAITED: usize = 92;
pub(super) const HANDLE_SENT: usize = 93;
pub(super) const HANDLE_PASSED: usize = 94;
pub(super) const HANDLE_MADE_WAITING: usize = 95;
/// Makings of a volume's view judged the same texture at another
/// residency (`super::same_texture`, `super::same_but_place`).
pub(super) const VOLUME_SAME: usize = 96;
/// Two each, as the video ones (of them only the title's objects): a
/// lock's write of a texture the host writes or wrote, uploaded into its
/// own host copy ([`super::lock_written`]).
pub(super) const LOCK_TEXTURES: usize = 107;
pub(super) const LOCK_BYTES: usize = 109;
pub(super) const LOCK_LEFT: usize = 111;
/// Of those Unmaps: with no host copy yet (its making fills it); of a
/// depth or multisampled texture (left out); of a texture the host
/// wrote by a copy or resolve; of a texture a GPU writer also wrote.
pub(super) const LOCK_NO_HOST: usize = 113;
pub(super) const LOCK_EXCLUDED: usize = 114;
pub(super) const LOCK_OF_HOST_WROTE: usize = 115;
pub(super) const LOCK_GPU_WROTE: usize = 116;
/// Six each, by what the slot showed (`super::SHOWED_SAME` and the
/// others): host slots made from a record of the registry (once each);
/// writes (makings, and holds begun) that came while a list that may run
/// before the new texture's copy was unfinished; of the same, those that
/// came with the copy not sent and nothing running on the card.
pub(super) const SLOT_MADE: usize = 117;
pub(super) const EXPOSED: usize = 123;
pub(super) const IDLE: usize = 129;
/// Holds: renewed for a later texture; flips; their submissions and
/// frames held, summed; six ways given up (`super::GAVE_UP_NOTHING`
/// and the others); binds that found their slot held (the old texture
/// shown, the record naming the new); microseconds of the drain's
/// makings of due slots.
pub(super) const HELD_NEWER: usize = 135;
pub(super) const FLIPS: usize = 136;
pub(super) const HELD_SUBMISSIONS: usize = 137;
pub(super) const HELD_FRAMES: usize = 138;
pub(super) const GIVEN_UP: usize = 139;
pub(super) const HELD_BINDS: usize = 145;
pub(super) const FLIP_US: usize = 146;
/// Slots showing a texture whose memory the title released
/// (`super::linger`): kept on it at the drain; made from a record with
/// a texture while they showed it, at once and (the next) held on it;
/// left on it by a record with no texture yet.
pub(super) const LINGER_BEGUN: usize = 155;
pub(super) const LINGER_MADE: usize = 156;
pub(super) const LINGER_KEPT: usize = 158;
/// Four, by `super::Reader`: pieces of title memory [`super::with_runs`]
/// found not all there.
pub(super) const UNREADABLE: usize = 147;
pub(super) const MISSING_BYTES: usize = 151;
/// Reads of an upload's bytes thrown away: their memory was released
/// while they were read.
pub(super) const READ_RELEASED: usize = 152;
/// Microseconds the texture thread, and the drains, read and detiled.
pub(super) const LATE_US: usize = 153;
pub(super) const DRAIN_READ_US: usize = 154;
/// Slots the title freed (`super::slot_freed`) while they showed a
/// texture of the registry or a released one; of slots freed, those
/// held then.
pub(super) const FREED_SHOWING: usize = 159;
pub(super) const FREED_HELD: usize = 160;
/// Freed slots held on what they showed (`super::freed_held`): holds
/// begun; freed again while held (must be 0); ended with the slot made
/// from its record (null) as `crate::slotfree` gave it back, and their
/// submissions and frames from the free, summed; ended by a view
/// written there while the pool did not have the slot (must be 0);
/// binds that found their slot so held.
pub(super) const FREED_BEGUN: usize = 161;
pub(super) const FREED_RENEWED: usize = 162;
pub(super) const FREED_ENDED: usize = 163;
pub(super) const FREED_SUBMISSIONS: usize = 164;
pub(super) const FREED_FRAMES: usize = 165;
pub(super) const FREED_WRITTEN: usize = 166;
pub(super) const FREED_BINDS: usize = 168;
/// Of the slots made null at the end of a linger, those whose record
/// names a mip handle the registry has a texture for (`super::nulled_naming`).
pub(super) const NULLED_NAMING: usize = 169;
pub(super) const COUNTS: usize = 170;
