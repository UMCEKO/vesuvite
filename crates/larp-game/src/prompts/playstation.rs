//! PlayStation prompts in place of the title's Xbox button pictures, drawn
//! here from lines and arcs into the shapes each icon already has (the hook
//! can redraw an icon's shapes, not add any).
//!
//! A, B, X and Y keep their disc and the colour of their letters, which
//! become cross, circle, square and triangle outlines about two thirds of
//! the disc across. The shoulders and triggers become near-square tags in
//! the frame's colour reading L1, R1, L2 and R2 in the host's font, in the
//! colour of the title's letters, outlined in that colour where the icon
//! has a shape to spare for it. The stick clicks read L3 and R3 in a
//! plain disc. View becomes the touchpad, outlined in the colour of View's
//! lines, and Menu the Options button, both silhouettes in the frame's
//! colour with no disc, and the direction pad
//! four separate arrows, the pressed ones bright and the others dim. The
//! sticks' directions keep their pictures.

use std::collections::HashMap;
use std::f64::consts::{FRAC_1_SQRT_2, TAU};

use larp_core::pad::PadControl;
use larp_formats::gfx::{self, Contour, Edge, Movie, Point, ShapeBody};

use super::{CELL_TWIPS, EmPoint, Glyph, Icons, Refusal, controls, read_icons};

/// A point in twips, y down, before it is rounded.
type Twips = [f64; 2];

/// The middle of an icon's cell, where the key caps are drawn too.
const CELL_MIDDLE: Twips = [CELL_TWIPS as f64 / 2.0; 2];

/// The share of its disc a letter of the title's button pictures takes
/// (14 to 15 of 30 to 33 pixels at 1440p, Series 1.0.2.1). The face
/// symbols are sized against the disc found from it.
const LETTER_IN_DISC: f64 = 0.46;
/// Each face symbol's own width and its stroke (the cross's bars), as
/// shares of the disc, as a PlayStation pad's symbols are drawn in prompts.
const CIRCLE: [f64; 2] = [0.715, 0.105];
const TRIANGLE: [f64; 2] = [0.755, 0.12];
const SQUARE: [f64; 2] = [0.62, 0.10];
const CROSS: [f64; 2] = [0.63, 0.12];
/// The triangle's height, as a share of its width.
const TRIANGLE_HEIGHT: f64 = 0.9;
/// How far the triangle's bounds are raised from the frame's middle, as a
/// share of its height, so that it looks centred: its centroid is a sixth
/// of its height low in its bounds, and a PlayStation pad's prompts leave it
/// about 4% of the disc low.
const TRIANGLE_RAISE: f64 = 0.11;
/// The room of a stick click's L3 or R3, its width and height as shares of
/// its plain disc.
const STICK_LETTERING: [f64; 2] = [0.71, 0.46];
/// The touchpad, as shares of the frame: its top edge's width, its bottom
/// edge's, its height, and how far its bottom edge bows down.
const TOUCHPAD_TOP: f64 = 1.2;
const TOUCHPAD_BOTTOM: f64 = 1.0;
const TOUCHPAD_HEIGHT: f64 = 0.5;
const TOUCHPAD_BOW: f64 = 0.06;
/// The Options button, as shares of the frame: a pill (its width and
/// height) under three short lines (their width, thickness and the gap
/// between them, and the gap above the pill), all about a capital letter
/// of the title's text tall.
const OPTIONS_PILL: [f64; 2] = [0.32, 0.544];
const OPTIONS_LINES: [f64; 3] = [0.48, 0.096, 0.08];
const OPTIONS_GAP: f64 = 0.112;
/// A shoulder's tag: its height as a multiple of the title's lettering's
/// (the lettering is 56% of the tag), its width as a share of its height,
/// its corners' radius as a share of its height, and the room of its
/// lettering as shares of its width and height.
const TAG_HEIGHT: f64 = 1.0 / 0.56;
const TAG_WIDTH: f64 = 1.2;
const TAG_CORNER: f64 = 0.2;
const TAG_LETTERING: [f64; 2] = [0.76, 0.56];
/// How much larger a bumper's tag is than a trigger's: as tall as a
/// capital letter of the title's text beside it.
const BUMPER_TAG: f64 = 1.5;
/// The direction pad's arrows, as shares of the icon's cell: how far each
/// reaches from the middle (each 40% of the cell long), its width, and the
/// gap from the middle to its point; the pressed arrows' colour and the
/// others'.
const DPAD_REACH: f64 = 0.45;
const DPAD_WIDTH: f64 = 0.28;
const DPAD_GAP: f64 = 0.05;
const DPAD_PRESSED: [u8; 4] = [0xFF; 4];
const DPAD_IDLE: [u8; 4] = [0x8A, 0x8A, 0x8A, 0xFF];

/// The face buttons' symbols.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Symbol {
    Cross,
    Circle,
    Square,
    Triangle,
}

/// What an icon becomes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Redraw {
    /// The front shape becomes the symbol.
    Face(Symbol),
    /// The back shape becomes a tag in the frame's colour and the front
    /// shape the lettering on it; the shapes between go.
    Bumper(&'static str),
    /// The back shape becomes a tag and the two front shapes, the title's
    /// two letters, the two characters on it; the shapes between (the rest
    /// of the Xbox trigger) go. A hold ring is not one of them: the title
    /// draws one around some of the prompts that use this icon.
    Trigger(&'static str),
    /// The back shape becomes a plain disc in the frame's colour, as large
    /// as the disc of the sticks' own icons, and the front shape the
    /// lettering on it; the shapes between (the click's arrow tabs) go. A
    /// hold ring is not one of them: the title draws one around some of
    /// the prompts that use this icon and not around others.
    Stick(&'static str),
    /// The back shape becomes the touchpad, in the frame's colour; the
    /// others go.
    Touchpad,
    /// The back shape becomes the Options button, in the frame's colour;
    /// the others go.
    Options,
    /// The back shape becomes the arrows not pressed, dim, and the front
    /// shape the pressed ones, both in the frame's colour; the others go.
    Dpad(&'static [PadControl]),
}

fn redraw(controls: &'static [PadControl]) -> Option<Redraw> {
    use PadControl as C;
    let pad = |control: &PadControl| matches!(control, C::Up | C::Down | C::Left | C::Right);
    Some(match controls {
        [C::A] => Redraw::Face(Symbol::Cross),
        [C::B] => Redraw::Face(Symbol::Circle),
        [C::X] => Redraw::Face(Symbol::Square),
        [C::Y] => Redraw::Face(Symbol::Triangle),
        [C::LeftShoulder] => Redraw::Bumper("L1"),
        [C::RightShoulder] => Redraw::Bumper("R1"),
        [C::LeftTrigger] => Redraw::Trigger("L2"),
        [C::RightTrigger] => Redraw::Trigger("R2"),
        [C::LeftStick] => Redraw::Stick("L3"),
        [C::RightStick] => Redraw::Stick("R3"),
        [C::View] => Redraw::Touchpad,
        [C::Menu] => Redraw::Options,
        _ if !controls.is_empty() && controls.iter().all(pad) => Redraw::Dpad(controls),
        _ => return None,
    })
}

/// Twice the signed area of a polygon: above zero when it runs clockwise
/// on the screen (y down).
fn turning(points: &[Twips]) -> f64 {
    let next = points.iter().cycle().skip(1);
    points
        .iter()
        .zip(next)
        .map(|(a, b)| a[0] * b[1] - b[0] * a[1])
        .sum()
}

/// A closed polygon through `points`, turned clockwise for a filled outline
/// or the other way for a hole, as [`gfx::shape`] fills them.
fn polygon(points: &[Twips], filled: bool) -> Contour<Twips> {
    let mut points = points.to_vec();
    if (turning(&points) > 0.0) != filled {
        points.reverse();
    }
    let start = points[0];
    Contour {
        start,
        edges: points[1..]
            .iter()
            .chain([&start])
            .map(|&point| Edge::Line(point))
            .collect(),
    }
}

/// A circle of eight curves, clockwise when `filled`.
fn circle(middle: Twips, radius: f64, filled: bool) -> Contour<Twips> {
    const CURVES: u32 = 8;
    let step = TAU / f64::from(CURVES) * if filled { 1.0 } else { -1.0 };
    let reach = radius / (step / 2.0).cos();
    let at = |angle: f64, from: f64| {
        [
            middle[0] + from * angle.cos(),
            middle[1] + from * angle.sin(),
        ]
    };
    let start = at(0.0, radius);
    let edges = (1..=CURVES)
        .map(|index| Edge::Curve {
            control: at((f64::from(index) - 0.5) * step, reach),
            to: if index == CURVES {
                start
            } else {
                at(f64::from(index) * step, radius)
            },
        })
        .collect();
    Contour { start, edges }
}

/// The triangle's three corners, apex first, `width` wide, its bounds
/// raised from `middle` so that it looks centred there.
fn triangle_corners(middle: Twips, width: f64) -> [Twips; 3] {
    let height = width * TRIANGLE_HEIGHT;
    let [x, y] = [middle[0], middle[1] - height * TRIANGLE_RAISE];
    [
        [x, y - height / 2.0],
        [x + width / 2.0, y + height / 2.0],
        [x - width / 2.0, y + height / 2.0],
    ]
}

/// `corners` drawn in by `by` on every side: scaled about their incentre.
fn inset(corners: [Twips; 3], by: f64) -> [Twips; 3] {
    let length = |a: Twips, b: Twips| (a[0] - b[0]).hypot(a[1] - b[1]);
    let [a, b, c] = corners;
    let sides = [length(b, c), length(c, a), length(a, b)];
    let perimeter: f64 = sides.iter().sum();
    let centre = [0, 1].map(|axis| {
        sides
            .iter()
            .zip(corners)
            .map(|(side, corner)| side * corner[axis])
            .sum::<f64>()
            / perimeter
    });
    let inradius = turning(&corners).abs() / perimeter;
    let scale = (inradius - by) / inradius;
    corners.map(|corner| [0, 1].map(|axis| centre[axis] + (corner[axis] - centre[axis]) * scale))
}

/// A face button's symbol around `middle`, in a disc `disc` across.
fn symbol(symbol: Symbol, middle: Twips, disc: f64) -> Vec<Contour<Twips>> {
    let [size, stroke] = match symbol {
        Symbol::Cross => CROSS,
        Symbol::Circle => CIRCLE,
        Symbol::Square => SQUARE,
        Symbol::Triangle => TRIANGLE,
    }
    .map(|share| share * disc);
    let [x, y] = middle;
    match symbol {
        Symbol::Cross => {
            // A plus of arms `reach` long and `stroke` wide, with flat ends,
            // turned an eighth of a turn: its corners then reach half the
            // cross's side.
            let half = stroke / 2.0;
            let reach = size * FRAC_1_SQRT_2 - half;
            let plus = [
                [half, reach],
                [half, half],
                [reach, half],
                [reach, -half],
                [half, -half],
                [half, -reach],
                [-half, -reach],
                [-half, -half],
                [-reach, -half],
                [-reach, half],
                [-half, half],
                [-half, reach],
            ];
            let turned =
                plus.map(|[u, v]| [x + (u - v) * FRAC_1_SQRT_2, y + (u + v) * FRAC_1_SQRT_2]);
            vec![polygon(&turned, true)]
        }
        Symbol::Circle => {
            let radius = size / 2.0;
            vec![
                circle(middle, radius, true),
                circle(middle, radius - stroke, false),
            ]
        }
        Symbol::Square => {
            let square = |half: f64| {
                [
                    [x - half, y - half],
                    [x + half, y - half],
                    [x + half, y + half],
                    [x - half, y + half],
                ]
            };
            vec![
                polygon(&square(size / 2.0), true),
                polygon(&square(size / 2.0 - stroke), false),
            ]
        }
        Symbol::Triangle => {
            let corners = triangle_corners(middle, size);
            vec![
                polygon(&corners, true),
                polygon(&inset(corners, stroke), false),
            ]
        }
    }
}

/// The touchpad around `middle`, sized against a frame `frame` across: a
/// filled silhouette wider than the frame and short, its top edge wider
/// than its bottom one, which bows down.
fn touchpad(middle: Twips, frame: f64) -> Contour<Twips> {
    touchpad_grown(middle, frame, 0.0)
}

/// [`touchpad`], `grow` larger on every side.
fn touchpad_grown(middle: Twips, frame: f64, grow: f64) -> Contour<Twips> {
    let [x, y] = middle;
    let (top, bottom) = (
        y - frame * TOUCHPAD_HEIGHT / 2.0 - grow,
        y + frame * TOUCHPAD_HEIGHT / 2.0 + grow,
    );
    let (wide, narrow) = (
        frame * TOUCHPAD_TOP / 2.0 + grow,
        frame * TOUCHPAD_BOTTOM / 2.0 + grow,
    );
    let start = [x - wide, top];
    Contour {
        start,
        edges: vec![
            Edge::Line([x + wide, top]),
            Edge::Line([x + narrow, bottom]),
            // A quadratic bows half as far as its control point.
            Edge::Curve {
                control: [x, bottom + 2.0 * frame * TOUCHPAD_BOW],
                to: [x - narrow, bottom],
            },
            Edge::Line(start),
        ],
    }
}

/// `contour` run the other way round: a filled outline becomes a hole.
fn reversed(contour: &Contour<Twips>) -> Contour<Twips> {
    // The points the edges run through, the start first and last.
    let mut points = vec![contour.start];
    points.extend(contour.edges.iter().map(|edge| match *edge {
        Edge::Line(to) | Edge::Curve { to, .. } => to,
    }));
    let edges = contour
        .edges
        .iter()
        .enumerate()
        .rev()
        .map(|(index, edge)| match *edge {
            Edge::Line(_) => Edge::Line(points[index]),
            Edge::Curve { control, .. } => Edge::Curve {
                control,
                to: points[index],
            },
        })
        .collect();
    Contour {
        start: *points.last().unwrap_or(&contour.start),
        edges,
    }
}

/// A band along the inside of a filled outline: the outline with `shrunk`
/// (the outline drawn smaller by the band's width) as its hole. Drawn over
/// the outline's own fill, it is that fill's edge in another colour, and
/// nothing grows past the outline.
fn ring(outline: Contour<Twips>, shrunk: &Contour<Twips>) -> Vec<Contour<Twips>> {
    vec![outline, reversed(shrunk)]
}

/// The width of the band along the edge of a tag or the touchpad, drawn in
/// a shape the icon no longer needs, as the title's own pictures have a
/// thin edge: as a share of the tag's height and of the frame.
const TAG_RING: f64 = 0.09;
const TOUCHPAD_RING: f64 = 0.06;

/// A filled box around `middle`, `half` its width and height, its corners
/// rounded by `radius`; clockwise.
fn rounded_box(middle: Twips, half: [f64; 2], radius: f64) -> Contour<Twips> {
    let [x, y] = middle;
    let (left, right, top, bottom) = (x - half[0], x + half[0], y - half[1], y + half[1]);
    let corner = |control: Twips, to: Twips| Edge::Curve { control, to };
    let start = [left + radius, top];
    Contour {
        start,
        edges: vec![
            Edge::Line([right - radius, top]),
            corner([right, top], [right, top + radius]),
            Edge::Line([right, bottom - radius]),
            corner([right, bottom], [right - radius, bottom]),
            Edge::Line([left + radius, bottom]),
            corner([left, bottom], [left, bottom - radius]),
            Edge::Line([left, top + radius]),
            corner([left, top], start),
        ],
    }
}

/// The Options button around `middle`, in a frame `frame` across: three
/// short lines over a small upright pill.
fn options(middle: Twips, frame: f64) -> Vec<Contour<Twips>> {
    let [x, y] = middle;
    let [pill_width, pill_height] = OPTIONS_PILL.map(|share| share * frame);
    let [width, thickness, gap] = OPTIONS_LINES.map(|share| share * frame);
    let lines = 3.0 * thickness + 2.0 * gap;
    let top = y - (lines + OPTIONS_GAP * frame + pill_height) / 2.0;
    let mut contours: Vec<Contour<Twips>> = (0..3)
        .map(|index| {
            let upper = top + f64::from(index) * (thickness + gap);
            polygon(
                &[
                    [x - width / 2.0, upper],
                    [x + width / 2.0, upper],
                    [x + width / 2.0, upper + thickness],
                    [x - width / 2.0, upper + thickness],
                ],
                true,
            )
        })
        .collect();
    let pill_middle = [x, top + lines + OPTIONS_GAP * frame + pill_height / 2.0];
    contours.push(rounded_box(
        pill_middle,
        [pill_width / 2.0, pill_height / 2.0],
        pill_width / 2.0,
    ));
    contours
}

/// The direction pad's arrow for `direction` around `middle`, in a frame
/// `frame` across: an arm pointing at the middle.
fn arrow(middle: Twips, frame: f64, direction: PadControl) -> Contour<Twips> {
    let (reach, half, gap) = (
        DPAD_REACH * frame,
        DPAD_WIDTH * frame / 2.0,
        DPAD_GAP * frame,
    );
    // Up's arrow, then turned a quarter at a time (y down).
    let up = [
        [-half, -reach],
        [half, -reach],
        [half, -gap - half],
        [0.0, -gap],
        [-half, -gap - half],
    ];
    let turn = |[u, v]: Twips| -> Twips {
        match direction {
            PadControl::Right => [-v, u],
            PadControl::Down => [-u, -v],
            PadControl::Left => [v, -u],
            _ => [u, v],
        }
    };
    let points = up.map(|point| {
        let [u, v] = turn(point);
        [middle[0] + u, middle[1] + v]
    });
    polygon(&points, true)
}

/// The left, top, right and bottom edges of a shape or of contours.
type Room = [f64; 4];

fn middle([left, top, right, bottom]: Room) -> Twips {
    [(left + right) / 2.0, (top + bottom) / 2.0]
}

/// The characters of `text` set in one row from `glyphs`, each its own
/// contours, y down from the baseline; and the room they take.
fn set(text: &str, glyphs: &HashMap<char, Glyph>) -> Option<(Vec<Vec<Contour<EmPoint>>>, Room)> {
    let mut pen = 0.0;
    let mut characters = Vec::new();
    for character in text.chars() {
        let glyph = glyphs.get(&character)?;
        let place = |[x, y]: EmPoint| [x + pen, -y];
        characters.push(
            glyph
                .contours
                .iter()
                .map(|contour| contour.map(place))
                .collect::<Vec<_>>(),
        );
        pen += glyph.advance_ems;
    }
    let room = characters.iter().flatten().flat_map(Contour::points).fold(
        [f64::MAX, f64::MAX, f64::MIN, f64::MIN],
        |[l, t, r, b], [x, y]| [l.min(x), t.min(y), r.max(x), b.max(y)],
    );
    (room[2] > room[0] && room[3] > room[1]).then_some((characters, room))
}

/// `text` from `glyphs`, as large as fits in `room` and centred in it,
/// each character's contours apart.
fn lettering(
    text: &str,
    glyphs: &HashMap<char, Glyph>,
    room: Room,
) -> Option<Vec<Vec<Contour<Twips>>>> {
    let (characters, own) = set(text, glyphs)?;
    let scale =
        ((room[2] - room[0]) / (own[2] - own[0])).min((room[3] - room[1]) / (own[3] - own[1]));
    let (to, from) = (middle(room), middle(own));
    let place = |[x, y]: EmPoint| [to[0] + (x - from[0]) * scale, to[1] + (y - from[1]) * scale];
    Some(
        characters
            .iter()
            .map(|contours| contours.iter().map(|contour| contour.map(place)).collect())
            .collect(),
    )
}

// Every point lies near the title's own icons, so the conversion keeps it.
#[expect(clippy::cast_possible_truncation, reason = "a position near one icon")]
fn rounded(contours: &[Contour<Twips>]) -> Vec<Contour> {
    contours
        .iter()
        .map(|contour| {
            contour.map(|[x, y]| Point {
                x: x.round() as i32,
                y: y.round() as i32,
            })
        })
        .collect()
}

/// A shoulder's tag in the middle of `frame`, for lettering `letters` tall
/// and no larger than the frame, then `scale` times that; and the room of
/// the lettering on it; and the tag drawn in by [`TAG_RING`] of its height,
/// for a band along its edge.
fn tag(frame: Room, letters: f64, scale: f64) -> (Contour<Twips>, Room, Contour<Twips>) {
    let height = (letters * TAG_HEIGHT).min(frame[3] - frame[1]);
    let width = (height * TAG_WIDTH).min(frame[2] - frame[0]);
    let [width, height] = [width * scale, height * scale];
    let [x, y] = middle(frame);
    let corner = height * TAG_CORNER;
    let box_ = rounded_box([x, y], [width / 2.0, height / 2.0], corner);
    let band = height * TAG_RING;
    let shrunk = rounded_box(
        [x, y],
        [width / 2.0 - band, height / 2.0 - band],
        (corner - band).max(0.0),
    );
    let [w, h] = [
        width * TAG_LETTERING[0] / 2.0,
        height * TAG_LETTERING[1] / 2.0,
    ];
    (box_, [x - w, y - h, x + w, y + h], shrunk)
}

/// How light a colour looks, 0 to 255 (the sRGB weights, alpha left out).
fn lightness([r, g, b, _]: [u8; 4]) -> f64 {
    0.2126 * f64::from(r) + 0.7152 * f64::from(g) + 0.0722 * f64::from(b)
}

/// Of `colours`, the one `letters` stand out on most.
fn to_read_on(letters: [u8; 4], colours: &[[u8; 4]]) -> [u8; 4] {
    let apart = |colour: [u8; 4]| (lightness(colour) - lightness(letters)).abs();
    colours
        .iter()
        .copied()
        .max_by(|a, b| apart(*a).total_cmp(&apart(*b)))
        .unwrap_or(letters)
}

/// What a tag is filled with under `letters`: one of `colours` they stand
/// out on, else white under dark letters and black under light ones (no
/// lettering on a tag of its own colour: the triggers' back shape is the
/// title's black outline, and their letters are black too).
fn tag_fill(letters: [u8; 4], colours: &[[u8; 4]]) -> [u8; 4] {
    let fill = to_read_on(letters, colours);
    if (lightness(fill) - lightness(letters)).abs() >= READABLE {
        fill
    } else if lightness(letters) < 128.0 {
        [0xFF; 4]
    } else {
        [0, 0, 0, 0xFF]
    }
}

/// The least difference in [`lightness`] lettering is read on.
const READABLE: f64 = 96.0;

/// A shape's room and the colour of its fill, when that is one colour.
fn look(movie: &Movie, shape: u16) -> Option<(Room, [u8; 4])> {
    let look = movie.shape_look(shape)?;
    let room = [look.low.x, look.low.y, look.high.x, look.high.y].map(f64::from);
    (room[2] > room[0] && room[3] > room[1]).then_some((room, look.rgba?))
}

/// The new bodies of one icon's shapes, back to front; `None` when the icon
/// keeps its picture.
fn redrawn(
    movie: &Movie,
    redraw: Redraw,
    shapes: &[u16],
    glyphs: &HashMap<char, Glyph>,
    stick_disc: Option<f64>,
) -> Option<Vec<ShapeBody>> {
    let [back, .., front] = *shapes else {
        return None;
    };
    let (frame, frame_rgba) = look(movie, back)?;
    let (room, rgba) = look(movie, front)?;
    let drawn = |contours: &[Contour<Twips>]| gfx::shape(front, rgba, &rounded(contours));
    // The face symbols' disc, from the letter's height.
    let disc = (room[3] - room[1]) / LETTER_IN_DISC;
    let across = (frame[2] - frame[0]).min(frame[3] - frame[1]);
    // The shapes between the back and the front, drawn empty.
    let between = || {
        shapes[1..shapes.len() - 1]
            .iter()
            .map(|&shape| gfx::shape(shape, rgba, &[]))
    };
    Some(match redraw {
        Redraw::Face(face) => vec![drawn(&symbol(face, middle(frame), disc))?],
        Redraw::Stick(text) => {
            let [x, y] = CELL_MIDDLE;
            let disc = stick_disc.unwrap_or(across);
            let [width, height] = STICK_LETTERING.map(|share| share * disc / 2.0);
            let room = [x - width, y - height, x + width, y + height];
            let mut bodies = vec![
                gfx::shape(
                    back,
                    frame_rgba,
                    &rounded(&[circle([x, y], disc / 2.0, true)]),
                )?,
                drawn(&lettering(text, glyphs, room)?.concat())?,
            ];
            bodies.extend(between().collect::<Option<Vec<_>>>()?);
            bodies
        }
        Redraw::Touchpad => {
            // The silhouette in the frame's colour, and around it, in the colour of the
            // title's own View lines (the front shape, which goes otherwise), an outline
            // that keeps it from reading as a dark box on a dark scene.
            let silhouette = touchpad(middle(frame), across);
            let shrunk = touchpad_grown(middle(frame), across, -across * TOUCHPAD_RING);
            let outline = ring(silhouette.clone(), &shrunk);
            let mut bodies = vec![gfx::shape(back, frame_rgba, &rounded(&[silhouette]))?];
            bodies.extend(between().collect::<Option<Vec<_>>>()?);
            bodies.push(gfx::shape(front, rgba, &rounded(&outline))?);
            bodies
        }
        Redraw::Options => {
            let button = options(middle(frame), across);
            let mut bodies = vec![gfx::shape(back, frame_rgba, &rounded(&button))?];
            bodies.extend(between().collect::<Option<Vec<_>>>()?);
            bodies.push(gfx::shape(front, rgba, &[])?);
            bodies
        }
        Redraw::Dpad(pressed) => {
            let directions = [
                PadControl::Up,
                PadControl::Right,
                PadControl::Down,
                PadControl::Left,
            ];
            let arrows = |on: bool| -> Vec<Contour<Twips>> {
                directions
                    .into_iter()
                    .filter(|direction| pressed.contains(direction) == on)
                    .map(|direction| arrow(CELL_MIDDLE, f64::from(CELL_TWIPS), direction))
                    .collect()
            };
            let mut bodies = vec![gfx::shape(back, DPAD_IDLE, &rounded(&arrows(false)))?];
            bodies.extend(between().collect::<Option<Vec<_>>>()?);
            bodies.push(gfx::shape(front, DPAD_PRESSED, &rounded(&arrows(true)))?);
            bodies
        }
        Redraw::Bumper(text) => {
            let (tag, room, shrunk) = tag(frame, room[3] - room[1], BUMPER_TAG);
            let outline = ring(tag.clone(), &shrunk);
            let mut bodies = vec![
                gfx::shape(back, frame_rgba, &rounded(&[tag]))?,
                drawn(&lettering(text, glyphs, room)?.concat())?,
            ];
            // The first shape between, when there is one, outlines the tag in the
            // letters' colour; the others go.
            let mut spare = shapes[1..shapes.len() - 1].iter();
            if let Some(&shape) = spare.next() {
                bodies.push(gfx::shape(shape, rgba, &rounded(&outline))?);
            }
            bodies.extend(spare.map(|&shape| gfx::shape(shape, rgba, &[])).collect::<Option<Vec<_>>>()?);
            bodies
        }
        Redraw::Trigger(text) => {
            // The two front shapes, left one first.
            let [.., _, next, _] = *shapes else {
                return None;
            };
            let (other, other_rgba) = look(movie, next)?;
            let mut pair = [(next, other, other_rgba), (front, room, rgba)];
            pair.sort_by(|a, b| middle(a.1)[0].total_cmp(&middle(b.1)[0]));
            let letters = other[3].max(room[3]) - other[1].min(room[1]);
            let (tag, room, shrunk) = tag(frame, letters, 1.0);
            let [first, second] = <[_; 2]>::try_from(lettering(text, glyphs, room)?).ok()?;
            let [(left, _, left_rgba), (right, _, right_rgba)] = pair;
            // The title's trigger is a black outline (the back shape), a white body (the
            // first shape between) and black letters. The tag is filled with whichever
            // of those two colours the letters stand out on, inside a band of the other
            // along its edge: a white tag with a thin black edge, as the other buttons
            // are white discs. (Filled with the back shape's black, it was a black box
            // with black letters.) With no shape between, the back shape is the tag,
            // in a colour the letters stand out on.
            let rest = &shapes[1..shapes.len() - 2];
            let mut bodies = match rest.first() {
                Some(&body) => {
                    let body_rgba = look(movie, body).map_or(frame_rgba, |(_, rgba)| rgba);
                    let fill = tag_fill(left_rgba, &[body_rgba, frame_rgba]);
                    let edge = if fill == frame_rgba { body_rgba } else { frame_rgba };
                    vec![
                        gfx::shape(back, edge, &rounded(&[tag]))?,
                        gfx::shape(body, fill, &rounded(&[shrunk]))?,
                    ]
                }
                None => vec![gfx::shape(
                    back,
                    tag_fill(left_rgba, &[frame_rgba]),
                    &rounded(&[tag]),
                )?],
            };
            bodies.push(gfx::shape(left, left_rgba, &rounded(&first))?);
            bodies.push(gfx::shape(right, right_rgba, &rounded(&second))?);
            bodies.extend(
                rest.iter()
                    .skip(1)
                    .map(|&shape| gfx::shape(shape, rgba, &[]))
                    .collect::<Option<Vec<_>>>()?,
            );
            bodies
        }
    })
}

/// `movie` with PlayStation symbols in the known icons, the lettering of
/// L1, R1, L2, R2, L3 and R3 drawn with `glyph`'s outlines.
#[cfg_attr(
    not(any(windows, test)),
    expect(dead_code, reason = "only the Windows hook draws the symbols")
)]
pub(crate) fn playstation(
    movie: &[u8],
    glyph: &dyn Fn(char) -> Option<Glyph>,
) -> Result<Vec<u8>, Refusal> {
    let Icons { movie, icons } = read_icons(movie)?;
    let glyphs: HashMap<char, Glyph> = "LR123"
        .chars()
        .filter_map(|character| Some((character, glyph(character)?)))
        .collect();
    // The plain disc of the sticks' own icons (a stick's L or R), for the
    // clicks' L3 and R3: its back shape's smaller side.
    let stick_disc = icons
        .iter()
        .find(|(number, _)| {
            controls(*number).is_some_and(|controls| {
                controls.len() == 4 && controls.contains(&PadControl::LeftStickUp)
            })
        })
        .and_then(|(_, shapes)| look(&movie, *shapes.first()?))
        .map(|(room, _)| (room[2] - room[0]).min(room[3] - room[1]));
    let bodies: Vec<ShapeBody> = icons
        .iter()
        .filter_map(|(number, shapes)| {
            let redraw = redraw(controls(*number)?)?;
            // What each redrawn icon was made of, once (the title reads the movie once): a
            // shape drawn in a colour that does not suit it is found from here.
            let colour = |shape: Option<&u16>| shape.and_then(|&shape| look(&movie, shape)).map(|(_, rgba)| rgba);
            tracing::info!(
                icon = number,
                ?redraw,
                shapes = shapes.len(),
                back = ?colour(shapes.first()),
                front = ?colour(shapes.last()),
                "prompts: PlayStation icon"
            );
            redrawn(&movie, redraw, shapes, &glyphs, stick_disc)
        })
        .flatten()
        .collect();
    if bodies.is_empty() {
        return Err(Refusal::NothingDrawn);
    }
    movie.replace_shapes(&bodies).ok_or(Refusal::Unreadable)
}

#[cfg(test)]
mod tests;
