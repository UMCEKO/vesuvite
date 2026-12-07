use larp_core::pad::PadControl;
use larp_formats::gfx::{self, Contour, Edge, Movie, Point, ShapeLook};

use super::super::fixtures::{icon_movie, known_icons};
use super::super::{Glyph, ICONS, Refusal, controls};
use super::{
    Redraw, Symbol, Twips, arrow, inset, options, playstation, polygon, redraw, ring,
    rounded, rounded_box, symbol, tag_fill, touchpad, triangle_corners, turning,
};

const WHITE: [u8; 4] = [0xFF; 4];
const LETTERS: [u8; 4] = [10, 20, 30, 0xFF];

/// A shape of one rectangle in one colour.
fn solid(id: u16, rgba: [u8; 4], [left, top, right, bottom]: [i32; 4]) -> gfx::ShapeBody {
    let point = |x, y| Point { x, y };
    let rectangle = Contour {
        start: point(left, top),
        edges: [
            point(right, top),
            point(right, bottom),
            point(left, bottom),
            point(left, top),
        ]
        .map(Edge::Line)
        .to_vec(),
    };
    gfx::shape(id, rgba, &[rectangle]).unwrap()
}

/// The icon number that pictures `wanted` alone.
fn number_of(wanted: PadControl) -> u16 {
    let (number, _) = known_icons()
        .into_iter()
        .find(|&(number, _)| controls(number) == Some(&[wanted][..]))
        .unwrap();
    u16::try_from(number).unwrap()
}

/// The front shape of the icon of `wanted`: the fixtures give icon n the
/// shapes 100n, 100n + 1 and 100n + 2, back to front.
fn front(wanted: PadControl) -> u16 {
    100 * number_of(wanted) + 2
}

fn is_trigger(number: u32) -> bool {
    matches!(
        controls(number),
        Some([PadControl::LeftTrigger | PadControl::RightTrigger])
    )
}

/// The fixture icons drawn like the title's: a frame filling the
/// 1280-twip cell, a shape, then the letter. A trigger's last two shapes
/// are its two letters, the left one first.
fn title_like() -> Vec<u8> {
    let fixture = icon_movie(&known_icons());
    let movie = Movie::parse(&fixture).unwrap();
    let bodies: Vec<_> = known_icons()
        .into_iter()
        .flat_map(|(number, shapes)| {
            let (next, front) = if is_trigger(number) {
                ([300, 320, 600, 960], [680, 320, 980, 960])
            } else {
                ([200, 200, 1080, 1080], [440, 320, 840, 960])
            };
            [
                solid(shapes[0], WHITE, [0, 0, 1280, 1280]),
                solid(shapes[1], LETTERS, next),
                solid(shapes[2], LETTERS, front),
            ]
        })
        .collect();
    movie.replace_shapes(&bodies).unwrap()
}

/// A square half an em wide on the baseline, clockwise with y up.
fn square(_: char) -> Option<Glyph> {
    Some(Glyph {
        contours: vec![Contour {
            start: [0.0, 0.0],
            edges: [[0.0, 0.5], [0.5, 0.5], [0.5, 0.0], [0.0, 0.0]]
                .map(Edge::Line)
                .to_vec(),
        }],
        advance_ems: 0.6,
    })
}

/// Each shape's look in a movie, by id.
fn looks(movie: &[u8]) -> Vec<(u16, Option<ShapeLook>)> {
    let parsed = Movie::parse(movie).unwrap();
    let mut ids: Vec<u16> = parsed.shape_counts().keys().copied().collect();
    ids.sort_unstable();
    ids.into_iter()
        .map(|id| (id, parsed.shape_look(id)))
        .collect()
}

fn look(movie: &[u8], id: u16) -> Option<ShapeLook> {
    Movie::parse(movie).unwrap().shape_look(id)
}

#[test]
fn every_redrawn_icon_changes_and_the_sticks_directions_keep_theirs() {
    let original = title_like();

    let redrawn = playstation(&original, &square).unwrap();

    for (number, shapes) in known_icons() {
        let changed = shapes
            .iter()
            .filter(|&&shape| look(&original, shape) != look(&redrawn, shape))
            .count();
        match controls(number).and_then(redraw) {
            Some(_) => assert!(changed > 0, "icon {number}"),
            None => assert_eq!(changed, 0, "icon {number}"),
        }
    }
    // A face symbol keeps the letters' colour.
    assert_eq!(
        look(&redrawn, front(PadControl::A)).unwrap().rgba,
        Some(LETTERS)
    );
}

#[test]
fn a_face_symbol_is_sized_against_the_disc_and_centred_in_the_frame() {
    let redrawn = playstation(&title_like(), &square).unwrap();

    // The letter was 640 twips tall, 46% of a 1391-twip disc, around the
    // frame's middle at 640. The cross is 63% of the disc (877), the
    // square 62% (863); the triangle 75.5% wide (1050), 0.9 of that tall
    // (945), and raised 11% of its height (104).
    let point = |x, y| Point { x, y };
    for (button, bounds) in [
        (PadControl::A, (point(202, 202), point(1078, 1078))),
        (PadControl::X, (point(209, 209), point(1071, 1071))),
        (PadControl::Y, (point(115, 63), point(1165, 1009))),
    ] {
        let drawn = look(&redrawn, front(button)).unwrap();
        assert_eq!((drawn.low, drawn.high), bounds, "{button:?}");
    }
}

/// The top and bottom of contours' points.
fn extent(contours: &[Contour<Twips>]) -> (f64, f64) {
    contours
        .iter()
        .flat_map(Contour::points)
        .fold((f64::MAX, f64::MIN), |(low, high), [_, y]| {
            (low.min(y), high.max(y))
        })
}

#[test]
fn each_symbol_has_its_stroke_and_keeps_its_hole_open() {
    let disc = 1000.0;
    // The square (62% of the disc) has its hole a tenth of the disc in
    // from each side, and the circle (71.5%) a ring 10.5% wide.
    let square = symbol(Symbol::Square, [500.0; 2], disc);
    let (top, _) = extent(&square[1..]);
    assert!((top - (500.0 - 310.0 + 100.0)).abs() < 1e-9);
    let circle = symbol(Symbol::Circle, [500.0; 2], disc);
    assert!((circle[0].start[0] - circle[1].start[0] - 105.0).abs() < 1e-9);
    assert!((circle[0].start[0] - 500.0 - 357.5).abs() < 1e-9);
    // The cross's bars are 12% of the disc wide: its shortest edges
    // are their flat ends.
    let cross = &symbol(Symbol::Cross, [500.0; 2], disc)[0];
    let mut from = cross.start;
    let mut shortest = f64::MAX;
    for edge in &cross.edges {
        let to = edge.points()[1];
        shortest = shortest.min((to[0] - from[0]).hypot(to[1] - from[1]));
        from = to;
    }
    assert!((shortest - 120.0).abs() < 1e-9, "{shortest}");
    // Every hole stays more than a third as tall as its outline.
    for face in [Symbol::Circle, Symbol::Square, Symbol::Triangle] {
        let contours = symbol(face, [500.0; 2], disc);
        let (outer, inner) = (extent(&contours[..1]), extent(&contours[1..]));
        assert!((inner.1 - inner.0) / (outer.1 - outer.0) > 0.35, "{face:?}");
    }
}

#[test]
fn the_touchpad_is_a_wide_short_silhouette_narrower_at_the_bottom() {
    let outline = touchpad([500.0; 2], 1000.0);

    // 1.2 frames wide at the top, one at the bottom, half a frame tall,
    // the bottom bowing down 0.06 of a frame (its control twice that).
    let corners: Vec<Twips> = outline.edges.iter().map(|edge| edge.points()[1]).collect();
    assert_eq!(outline.start, [-100.0, 250.0]);
    assert_eq!(
        corners,
        [
            [1100.0, 250.0],
            [1000.0, 750.0],
            [0.0, 750.0],
            [-100.0, 250.0]
        ]
    );
    assert_eq!(outline.edges[2].points()[0], [500.0, 870.0]);
}

#[test]
fn a_stick_click_reads_its_label_in_a_plain_disc() {
    // The click's frame narrower than the sticks' own discs (1280).
    let click = front(PadControl::LeftStick);
    let original = {
        let movie = title_like();
        let parsed = Movie::parse(&movie).unwrap();
        parsed
            .replace_shapes(&[solid(click - 2, WHITE, [100, 0, 1180, 1280])])
            .unwrap()
    };

    let redrawn = playstation(&original, &square).unwrap();

    let disc = look(&redrawn, click - 2).unwrap();
    let label = look(&redrawn, click).unwrap();
    // The frame becomes a plain disc as large as the sticks' own icons'
    // (its curves stay inside), in the frame's colour, around the
    // title's letter.
    let point = |x, y| Point { x, y };
    assert_eq!((disc.low, disc.high), (point(0, 0), point(1280, 1280)));
    assert_eq!(disc.rgba, Some(WHITE));
    // "L3", two half-em squares 1.1 ems wide, fill the 909 twips (71%
    // of the disc) of its room, around the disc's middle.
    assert_eq!((label.low.x, label.high.x), (186, 1094));
    assert!((label.low.y + label.high.y - 2 * 640).abs() <= 1);
    // The shape between (the click's arrow tabs) goes.
    let tabs = look(&redrawn, click - 1).unwrap();
    assert_eq!((tabs.low, tabs.high), (point(0, 0), point(0, 0)));
}

#[test]
fn a_shoulder_becomes_a_tag_reading_its_name() {
    let redrawn = playstation(&title_like(), &square).unwrap();
    let bumper = front(PadControl::LeftShoulder);

    let tag = look(&redrawn, bumper - 2).unwrap();
    let label = look(&redrawn, bumper).unwrap();

    // The letter was 640 twips tall, so a trigger's tag would be 1143
    // tall and 1280 wide (the frame's width). A bumper's is half as large
    // again, in the frame's colour, with the lettering inside it in the
    // letters' colour.
    assert_eq!((tag.low.x, tag.high.x), (-320, 1600));
    assert_eq!((tag.low.y, tag.high.y), (-217, 1497));
    assert_eq!((tag.rgba, label.rgba), (Some(WHITE), Some(LETTERS)));
    assert!(label.low.x > tag.low.x && label.high.x < tag.high.x);
    assert!((label.low.y + label.high.y - 2 * 640).abs() <= 1);
    // The shape between outlines the tag in the letters' colour, along
    // its inside edge, so no larger than the tag.
    let outline = look(&redrawn, bumper - 1).unwrap();
    assert_eq!(outline.rgba, Some(LETTERS));
    assert_eq!((outline.low, outline.high), (tag.low, tag.high));
}

/// The fixture with its left trigger drawn in four shapes: a frame in
/// `frame`, a piece of the Xbox trigger in `body`, then its two letters in
/// `letters`. The movie, and the trigger's first shape.
fn four_shape_trigger(frame: [u8; 4], body: [u8; 4], letters: [u8; 4]) -> (Vec<u8>, u16) {
    use PadControl as C;
    let mut icons = known_icons();
    let trigger = icons
        .iter_mut()
        .find(|(number, _)| controls(*number) == Some(&[C::LeftTrigger][..]))
        .unwrap();
    let first = trigger.1[0];
    trigger.1 = vec![first, first + 1, first + 2, first + 3];
    let fixture = icon_movie(&icons);
    let bodies: Vec<_> = icons
        .iter()
        .flat_map(|(_, shapes)| {
            let four = shapes.len() == 4;
            let last = shapes.len() - 1;
            shapes.iter().enumerate().map(move |(at, &shape)| match at {
                0 if four => solid(shape, frame, [0, 0, 1280, 1280]),
                0 => solid(shape, WHITE, [0, 0, 1280, 1280]),
                _ if at == last && four => solid(shape, letters, [680, 320, 980, 960]),
                _ if at == last => solid(shape, LETTERS, [680, 320, 980, 960]),
                _ if at == last - 1 && four => solid(shape, letters, [300, 320, 600, 960]),
                _ if four => solid(shape, body, [100, 100, 1180, 1180]),
                _ => solid(shape, LETTERS, [1100, 200, 1180, 1080]),
            })
        })
        .collect();
    let movie = Movie::parse(&fixture)
        .unwrap()
        .replace_shapes(&bodies)
        .unwrap();
    (movie, first)
}

#[test]
fn a_trigger_drawn_in_four_shapes_keeps_nothing_of_the_xbox_trigger() {
    let (original, first) = four_shape_trigger(WHITE, LETTERS, LETTERS);

    let redrawn = playstation(&original, &square).unwrap();

    // The tag is filled with the colour the letters stand out on (the
    // frame's white here), inside a band of the other along its edge:
    // the piece of the Xbox trigger is the tag's fill, drawn in by the
    // band, and nothing of the trigger stays.
    let (tag, piece) = (
        look(&redrawn, first).unwrap(),
        look(&redrawn, first + 1).unwrap(),
    );
    assert_eq!((tag.rgba, piece.rgba), (Some(LETTERS), Some(WHITE)));
    assert!(piece.low.x > tag.low.x && piece.high.x < tag.high.x);
    assert!(piece.low.y > tag.low.y && piece.high.y < tag.high.y);
    // And the letters still read L2 on the tag.
    let (left, right) = (
        look(&redrawn, first + 2).unwrap(),
        look(&redrawn, first + 3).unwrap(),
    );
    assert!(left.high.x < right.low.x);
}

#[test]
fn a_trigger_with_a_black_outline_and_black_letters_is_a_white_tag() {
    // As the title draws its triggers: a black outline, a white body and
    // black letters. Filled with the outline's black, the tag was a black
    // box with black letters on it.
    const BLACK: [u8; 4] = [0, 0, 0, 0xFF];
    let (original, first) = four_shape_trigger(BLACK, WHITE, BLACK);

    let redrawn = playstation(&original, &square).unwrap();

    let (edge, fill, letter) = (
        look(&redrawn, first).unwrap(),
        look(&redrawn, first + 1).unwrap(),
        look(&redrawn, first + 2).unwrap(),
    );
    assert_eq!(
        (edge.rgba, fill.rgba, letter.rgba),
        (Some(BLACK), Some(WHITE), Some(BLACK))
    );
    assert!(fill.low.x > edge.low.x && fill.high.x < edge.high.x);
    assert!(letter.low.x > fill.low.x && letter.high.y < fill.high.y);
}

#[test]
fn a_tag_is_never_filled_with_its_letters_colour() {
    const BLACK: [u8; 4] = [0, 0, 0, 0xFF];
    assert_eq!(tag_fill(BLACK, &[BLACK]), WHITE);
    assert_eq!(tag_fill(WHITE, &[WHITE]), BLACK);
    assert_eq!(tag_fill(BLACK, &[BLACK, WHITE]), WHITE);
    assert_eq!(tag_fill(LETTERS, &[WHITE]), WHITE);
    // Light grey under black letters is read on; under white ones it is not.
    let grey = [0xC8, 0xC8, 0xC8, 0xFF];
    assert_eq!(tag_fill(BLACK, &[grey]), grey);
    assert_eq!(tag_fill(WHITE, &[grey]), BLACK);
}

#[test]
fn a_trigger_puts_its_two_characters_on_its_tag() {
    let redrawn = playstation(&title_like(), &square).unwrap();
    let trigger = front(PadControl::LeftTrigger);

    let tag = look(&redrawn, trigger - 2).unwrap();
    let left = look(&redrawn, trigger - 1).unwrap();
    let right = look(&redrawn, trigger).unwrap();

    // "L" in the left letter's shape and "2" in the right one's, both
    // on the tag and around its middle.
    assert!(tag.low.x <= left.low.x && left.high.x < right.low.x);
    assert!(right.high.x <= tag.high.x);
    for drawn in [left, right] {
        assert!((drawn.low.y + drawn.high.y - 2 * 640).abs() <= 1);
    }
}

#[test]
fn a_trigger_with_no_shape_to_spare_is_a_tag_its_letters_stand_out_on() {
    // The fixture's triggers are a frame and their two letters.
    let redrawn = playstation(&title_like(), &square).unwrap();
    let trigger = front(PadControl::LeftTrigger);

    let tag = look(&redrawn, trigger - 2).unwrap();

    // The frame's white, which the dark letters stand out on.
    assert_eq!(tag.rgba, Some(WHITE));
}

#[test]
fn the_touchpad_is_outlined_in_the_colour_of_views_lines() {
    let redrawn = playstation(&title_like(), &square).unwrap();
    let view = front(PadControl::View);

    let silhouette = look(&redrawn, view - 2).unwrap();
    let outline = look(&redrawn, view).unwrap();

    // The silhouette keeps the frame's colour; View's lines become a band
    // in their own colour along its inside edge.
    assert_eq!((silhouette.rgba, outline.rgba), (Some(WHITE), Some(LETTERS)));
    assert_eq!((outline.low, outline.high), (silhouette.low, silhouette.high));
}

/// The points a contour runs through, its start first and last.
fn through(contour: &Contour<Twips>) -> Vec<Twips> {
    std::iter::once(contour.start)
        .chain(contour.edges.iter().map(|edge| match *edge {
            Edge::Line(to) | Edge::Curve { to, .. } => to,
        }))
        .collect()
}

#[test]
fn a_ring_is_the_outline_with_the_shrunk_outline_as_its_hole() {
    let outer = rounded_box([500.0; 2], [200.0, 100.0], 20.0);
    let inner = rounded_box([500.0; 2], [180.0, 80.0], 2.0);
    let band = ring(outer.clone(), &inner);

    // The outline as it was, then the hole through the same points as
    // the shrunk outline, the other way round.
    assert_eq!(band.len(), 2);
    assert_eq!(band[0], outer);
    let mut back = through(&inner);
    back.reverse();
    assert_eq!(through(&band[1]), back);
    assert!(turning(&through(&band[0])) > 0.0);
    assert!(turning(&through(&band[1])) < 0.0);
}

#[test]
fn menu_becomes_the_options_button_with_no_disc() {
    let redrawn = playstation(&title_like(), &square).unwrap();
    let menu = front(PadControl::Menu);

    let button = look(&redrawn, menu - 2).unwrap();

    // Three lines 48% of the frame wide over a pill 32% wide, all 110%
    // of the frame tall around its middle, in the frame's colour.
    assert_eq!(button.rgba, Some(WHITE));
    assert_eq!((button.low.x, button.high.x), (333, 947));
    assert_eq!((button.low.y, button.high.y), (-67, 1347));
    for gone in [menu - 1, menu] {
        let gone = look(&redrawn, gone).unwrap();
        assert_eq!(
            (gone.low, gone.high),
            (Point { x: 0, y: 0 }, Point { x: 0, y: 0 })
        );
    }
    assert_eq!(options([0.0; 2], 1000.0).len(), 4);
}

#[test]
fn the_pad_is_four_arrows_the_pressed_ones_bright() {
    use PadControl as C;
    let redrawn = playstation(&title_like(), &square).unwrap();
    let up = front(C::Up);

    let dim = look(&redrawn, up - 2).unwrap();
    let bright = look(&redrawn, up).unwrap();

    // Up alone is solid white, above the cell's middle; the three others
    // solid mid-grey.
    assert_eq!(bright.rgba, Some(WHITE));
    assert_eq!(dim.rgba, Some([0x8A, 0x8A, 0x8A, 0xFF]));
    assert!(bright.high.y < 640);
    assert!(dim.high.y > 640 && dim.low.x < 640 && dim.high.x > 640);
    // Each arrow is a five-sided arm pointing at the middle, apart from
    // the others.
    for direction in [C::Up, C::Right, C::Down, C::Left] {
        let arm = arrow([0.0; 2], 1000.0, direction);
        assert_eq!(arm.edges.len(), 5, "{direction:?}");
        let nearest = arm
            .points()
            .map(|[x, y]| x.hypot(y))
            .fold(f64::MAX, f64::min);
        assert!((nearest - 50.0).abs() < 1e-9, "{direction:?}");
    }
}

#[test]
fn an_icon_whose_letter_is_not_one_colour_keeps_its_picture() {
    let mut gradient = title_like();
    let id = front(PadControl::A);
    // The letter's fill made a gradient (type 0x10). The shape's tag
    // is a long header, a length, then the id, the bounds, the count of
    // fills and the first one's type.
    let header = ((32u16 << 6) | 0x3F).to_le_bytes();
    let tag = gradient
        .windows(8)
        .position(|bytes| bytes[..2] == header && bytes[6..] == id.to_le_bytes())
        .unwrap();
    let bounds = tag + 8;
    let width = usize::from(gradient[bounds] >> 3);
    let fill = bounds + (5 + 4 * width).div_ceil(8) + 1;
    gradient[fill] = 0x10;
    assert_eq!(look(&gradient, id).unwrap().rgba, None);

    let redrawn = playstation(&gradient, &square).unwrap();

    assert_eq!(look(&redrawn, id), look(&gradient, id));
}

#[test]
fn lettering_without_glyphs_leaves_the_shoulders_alone() {
    let original = title_like();

    let redrawn = playstation(&original, &|_| None).unwrap();

    let bumper = front(PadControl::LeftShoulder);
    let cross = front(PadControl::A);
    assert_eq!(look(&redrawn, bumper), look(&original, bumper));
    assert_ne!(look(&redrawn, cross), look(&original, cross));
}

#[test]
fn a_movie_that_is_not_the_icon_movie_or_has_no_letters_is_refused() {
    assert_eq!(playstation(b"GFX", &square), Err(Refusal::NotIconMovie));
    // The fixtures' own shapes have no bounds to read.
    assert_eq!(
        playstation(&icon_movie(&known_icons()), &square),
        Err(Refusal::NothingDrawn)
    );
}

#[test]
fn every_symbol_is_filled_outside_and_hollow_inside() {
    let corners = |contour: &Contour<Twips>| -> Vec<Twips> {
        std::iter::once(contour.start)
            .chain(contour.edges.iter().map(|edge| edge.points()[1]))
            .collect()
    };
    let mut drawn: Vec<(String, Vec<Contour<Twips>>)> = [
        Symbol::Cross,
        Symbol::Circle,
        Symbol::Square,
        Symbol::Triangle,
    ]
    .into_iter()
    .map(|face| (format!("{face:?}"), symbol(face, [640.0, 640.0], 640.0)))
    .collect();
    drawn.push(("touchpad".to_owned(), vec![touchpad([640.0; 2], 1280.0)]));
    for (name, contours) in &drawn {
        assert!(turning(&corners(&contours[0])) > 0.0, "{name}");
        for hole in &contours[1..] {
            assert!(turning(&corners(hole)) < 0.0, "{name}");
        }
        // Closed once rounded, as a shape needs.
        assert!(gfx::shape(1, WHITE, &rounded(contours)).is_some(), "{name}");
    }
    assert_eq!(symbol(Symbol::Cross, [0.0; 2], 6.0).len(), 1);
}

#[test]
fn every_icon_becomes_a_symbol_a_label_or_keeps_its_picture() {
    use PadControl as C;
    for &(number, controls) in ICONS {
        let expected = match controls {
            [C::A] => Some(Redraw::Face(Symbol::Cross)),
            [C::B] => Some(Redraw::Face(Symbol::Circle)),
            [C::X] => Some(Redraw::Face(Symbol::Square)),
            [C::Y] => Some(Redraw::Face(Symbol::Triangle)),
            [C::LeftShoulder] => Some(Redraw::Bumper("L1")),
            [C::RightShoulder] => Some(Redraw::Bumper("R1")),
            [C::LeftTrigger] => Some(Redraw::Trigger("L2")),
            [C::RightTrigger] => Some(Redraw::Trigger("R2")),
            [C::LeftStick] => Some(Redraw::Stick("L3")),
            [C::RightStick] => Some(Redraw::Stick("R3")),
            [C::View] => Some(Redraw::Touchpad),
            [C::Menu] => Some(Redraw::Options),
            [C::Up | C::Down | C::Left | C::Right, ..] => Some(Redraw::Dpad(controls)),
            // The sticks' directions keep their pictures.
            _ => None,
        };
        assert_eq!(redraw(controls), expected, "icon {number}");
    }
    let redrawn: Vec<u32> = ICONS
        .iter()
        .filter(|(_, controls)| redraw(controls).is_some())
        .map(|&(number, _)| number)
        .collect();
    let mut expected: Vec<u32> = (4..=11).collect();
    expected.extend([16, 25]);
    expected.extend(30..=39);
    assert_eq!(redrawn, expected);
}

#[test]
fn every_drawn_outline_is_closed_and_stays_in_the_cell() {
    let in_cell = |point: Twips| point.iter().all(|&at| (0.0..=1280.0).contains(&at));
    let outlines: Vec<Vec<Contour<Twips>>> = [
        Symbol::Cross,
        Symbol::Circle,
        Symbol::Square,
        Symbol::Triangle,
    ]
    .into_iter()
    .map(|face| symbol(face, [640.0, 640.0], 640.0))
    .collect();
    for contours in &outlines {
        assert!(contours.iter().flat_map(Contour::points).all(in_cell));
        for contour in rounded(contours) {
            assert_eq!(contour.edges.last().unwrap().points()[1], contour.start);
        }
    }
    // And every shape of a redrawn movie, curves' controls included,
    // but those drawn larger than their frame: the touchpad and its
    // outline, Options, and a bumper's tag, its outline and lettering.
    let original = title_like();
    let redrawn = playstation(&original, &square).unwrap();
    let mut larger: Vec<u16> = [
        PadControl::View,
        PadControl::Menu,
        PadControl::LeftShoulder,
        PadControl::RightShoulder,
    ]
    .map(|control| front(control) - 2)
    .to_vec();
    larger.push(front(PadControl::View));
    larger.extend([PadControl::LeftShoulder, PadControl::RightShoulder].map(|control| front(control) - 1));
    for ((_, before), (id, after)) in looks(&original).into_iter().zip(looks(&redrawn)) {
        let after = after.unwrap();
        // A bumper's lettering grows with its tag.
        let label = |shoulder| front(shoulder) == id;
        let bumper = label(PadControl::LeftShoulder) || label(PadControl::RightShoulder);
        if Some(after) != before && !larger.contains(&id) && !bumper {
            assert!(after.low.x >= 0 && after.low.y >= 0, "{id}");
            assert!(after.high.x <= 1280 && after.high.y <= 1280, "{id}");
        }
    }
}

#[test]
fn a_movie_with_too_few_icons_is_left_as_it_is() {
    // 19 known icons, the face buttons among them: some other movie.
    let mut icons = known_icons();
    icons.retain(|&(number, _)| number >= 21);
    icons.truncate(19);

    assert_eq!(
        playstation(&icon_movie(&icons), &square),
        Err(Refusal::NotIconMovie)
    );
}

#[test]
fn the_triangle_is_drawn_in_evenly() {
    let corners = triangle_corners([0.0, 0.0], 600.0);
    let inner = inset(corners, 100.0);

    // Each inner corner lies 100 twips inside the two sides it meets.
    let distance = |point: Twips, a: Twips, b: Twips| {
        ((b[0] - a[0]) * (a[1] - point[1]) - (a[0] - point[0]) * (b[1] - a[1])).abs()
            / (b[0] - a[0]).hypot(b[1] - a[1])
    };
    for index in 0..3 {
        let (a, b) = (corners[index], corners[(index + 1) % 3]);
        for corner in [inner[index], inner[(index + 1) % 3]] {
            assert!((distance(corner, a, b) - 100.0).abs() < 1e-6);
        }
    }
    let filled = polygon(&corners, true);
    assert_eq!(filled.edges.last().unwrap().points()[1], filled.start);
}
