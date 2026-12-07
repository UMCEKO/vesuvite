//! Scaleform GFx movies: the `GFX` container around a SWF tag stream.
//!
//! Reads an uncompressed movie's shapes, sprites, placements and class
//! names, writes solid vector shapes, and builds a copy of a movie with some
//! of its shapes replaced. It does not read compressed (`CFX`) movies, and it
//! does not interpret scripts, fonts, bitmaps or placement matrices.

use std::collections::HashMap;
use std::ops::Range;

mod movie;
mod read;
mod shape;

pub use movie::*;
pub use shape::*;
use read::*;

/// Tag codes of the SWF tag stream.
const END: u16 = 0;
const SHOW_FRAME: u16 = 1;
const PLACE_OBJECT: u16 = 4;
const REMOVE_OBJECT: u16 = 5;
const DEFINE_BUTTON: u16 = 7;
const DEFINE_BUTTON_2: u16 = 34;
const PLACE_OBJECT_2: u16 = 26;
const REMOVE_OBJECT_2: u16 = 28;
const DEFINE_SHAPE_3: u16 = 32;
const DEFINE_SPRITE: u16 = 39;
const PLACE_OBJECT_3: u16 = 70;
const SYMBOL_CLASS: u16 = 76;

/// A tag header's length field when the real length follows as a `u32`.
const LONG_TAG: u16 = 0x3F;
/// `PlaceObject2` flags: the placement changes the character at its depth,
/// and it names a character.
const PLACE_MOVES: u8 = 1;
const PLACE_NAMES_CHARACTER: u8 = 2;
/// A `PlaceObject2` flag: the placed character is a mask over deeper ones.
const PLACE_CLIPS: u8 = 0x40;
/// Style change flags of a shape record.
const MOVE_TO: u32 = 0b00001;
const FILL_STYLE_0: u32 = 0b00010;
/// The bytes of a movie's header: `GFX`, a version and the movie's length.
pub const HEADER_BYTES: usize = 8;
/// The widest signed field a shape's bounds or a move can have, bits.
const WIDEST_FIELD_BITS: u32 = 31;
/// The widest signed delta an edge can have, bits (a 4-bit count plus 2).
const WIDEST_EDGE_BITS: u32 = 17;

/// A position in twips (a twentieth of a pixel), y down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

/// One edge of a contour, from where the previous one ended, in points of
/// some kind `P` (twips for a shape).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edge<P = Point> {
    Line(P),
    /// A quadratic curve.
    Curve {
        control: P,
        to: P,
    },
}

impl<P: Copy> Edge<P> {
    /// The edge's control and end; a line's control is its end.
    pub fn points(self) -> [P; 2] {
        match self {
            Self::Line(to) => [to, to],
            Self::Curve { control, to } => [control, to],
        }
    }

    /// The same edge with every point moved by `place`.
    pub fn map<Q>(self, place: impl Fn(P) -> Q) -> Edge<Q> {
        match self {
            Self::Line(to) => Edge::Line(place(to)),
            Self::Curve { control, to } => Edge::Curve {
                control: place(control),
                to: place(to),
            },
        }
    }
}

/// One closed outline, in points of some kind `P` (twips for a shape).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Contour<P = Point> {
    pub start: P,
    pub edges: Vec<Edge<P>>,
}

impl<P: Copy> Contour<P> {
    /// Its start, then each edge's control and end.
    pub fn points(&self) -> impl Iterator<Item = P> + '_ {
        std::iter::once(self.start).chain(self.edges.iter().flat_map(|edge| edge.points()))
    }

    /// The same outline with every point moved by `place`.
    pub fn map<Q>(&self, place: impl Fn(P) -> Q) -> Contour<Q> {
        Contour {
            start: place(self.start),
            edges: self.edges.iter().map(|edge| edge.map(&place)).collect(),
        }
    }

    /// Whether its last edge ends where it starts.
    fn closed(&self) -> bool
    where
        P: PartialEq,
    {
        self.edges
            .last()
            .is_some_and(|edge| edge.points()[1] == self.start)
    }
}

/// The body of a `DefineShape3` tag, made by [`shape`]. It carries the id
/// of the shape it defines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShapeBody {
    id: u16,
    bytes: Vec<u8>,
}

/// What one placement tag does at its depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    /// A character placed at a free depth.
    Place(u16),
    /// A character placed at a free depth as a mask over deeper ones.
    Mask(u16),
    /// The character at the depth replaced by this one.
    Replace(u16),
    /// The character at the depth moved or recoloured.
    Modify,
    /// The character at the depth removed.
    Remove,
    /// A placement this module does not read (`PlaceObject3`).
    Unread,
}

/// A depth of a timeline: deeper characters are drawn first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Depth(pub u16);

/// One placement tag of a timeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    /// The frame it is in, counted from 0.
    pub frame: u16,
    pub depth: Depth,
    pub change: Change,
}

/// A sprite and its own timeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sprite {
    pub id: u16,
    pub placements: Vec<Placement>,
}

/// One tag of a tag stream: its code, where its header starts and its body.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Tag {
    code: u16,
    start: usize,
    body: Range<usize>,
}

fn u16_at(bytes: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(*bytes.get(at..)?.first_chunk()?))
}

fn u32_at(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(*bytes.get(at..)?.first_chunk()?))
}

/// An uncompressed movie with its top-level tags listed.
pub struct Movie<'a> {
    bytes: &'a [u8],
    /// Where the first tag starts, after the header.
    first: usize,
    tags: Vec<Tag>,
    /// How many `DefineShape3` tags define each shape id.
    shape_counts: HashMap<u16, usize>,
}

/// A defined shape seen from outside: its bounds in twips, and the colour
/// of its first fill style when that fill is solid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShapeLook {
    /// The left and top edges.
    pub low: Point,
    /// The right and bottom edges.
    pub high: Point,
    pub rgba: Option<[u8; 4]>,
}

#[cfg(test)]
mod tests;
