//! Hooks in the title's own code, placed before it runs: the table for
//! the build is `larp_game::hooks`, the detours are the loader's, and
//! what a hook learns goes to the graphics side.

mod display;
mod frame;
mod heaps;
mod pager;
#[cfg(test)]
mod tests;

pub use display::*;
pub use frame::*;
pub use heaps::*;
pub use pager::*;
