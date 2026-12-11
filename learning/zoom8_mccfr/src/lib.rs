#[path = "../../../candidate/src/cards.rs"]
pub mod cards;
#[path = "../../../candidate/src/engine.rs"]
pub mod engine;
#[path = "../../../candidate/src/eval.rs"]
pub mod eval;
pub mod game;
mod packed_arena;
mod packed_index;
pub mod index_reserve;
pub mod store;
pub mod street_stats;
pub mod trainer;
pub mod capture_updates;
pub mod cpu_workers;
pub mod synthetic;
pub use abstraction as sha_abstraction;
pub use blueprint as sha_blueprint;
pub use sha_cards;

pub mod checkpoint_io;
pub mod checkpoint_encoding;

pub use checkpoint_io as io;

pub mod snapshot;
#[cfg(feature = "online-qa")]
#[path = "../tests/support/online_growth_digest.rs"]
pub mod online_growth_digest;

#[cfg(windows)]
pub use blueprint::windows_compat;

pub mod wide_snapshot;

/// Shared by the training stop check and the scratch buffer for strategy sums.
/// Only the dedicated Linux server build reserves 64 GiB. Desktop builds keep 4 GiB.
pub const AVAILABLE_RAM_FLOOR_BYTES: u64 =
    if cfg!(all(target_os = "linux", feature = "server-ram64")) { 64 << 30 } else { 4 << 30 };

pub mod public_state;
pub mod mixed;


mod worker_choice;
