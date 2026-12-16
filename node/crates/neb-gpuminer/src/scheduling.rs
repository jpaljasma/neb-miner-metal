//! Give mining precedence when Sky also has work. On Apple silicon QoS
//! guides core selection. The scheduler retains control of physical placement.
use std::sync::Once;

unsafe extern "C" {
    fn pthread_set_qos_class_self_np(class: u32, relative_priority: i32) -> i32;
}

// Values from sys/qos.h. Never request real-time or user-interactive scheduling.
const USER_INITIATED: u32 = 0x19;
const BACKGROUND: u32 = 0x09;

fn request(class: u32) {
    static WARNING: Once = Once::new();
    // SAFETY: The Darwin API affects only the current pthread. Both classes
    // accept relative priority zero and no pointers cross the FFI boundary.
    let error = unsafe { pthread_set_qos_class_self_np(class, 0) };
    if error != 0 {
        WARNING.call_once(|| eprintln!("macOS thread priority unavailable ({error}), keeping system scheduling"));
    }
}

pub(crate) fn mining() {
    request(USER_INITIATED);
}

/// Called on the dedicated client and every scoped Sky search thread.
pub fn sky() {
    request(BACKGROUND);
}

#[test]
fn priorities_are_thread_local() {
    unsafe extern "C" {
        fn qos_class_self() -> u32;
    }
    let class = || {
        // SAFETY: Darwin returns the calling pthread's QoS class.
        unsafe { qos_class_self() }
    };
    let before = class();
    std::thread::scope(|s| {
        let high = s.spawn(|| {
            mining();
            class()
        });
        let low = s.spawn(|| {
            sky();
            class()
        });
        assert_eq!(high.join().unwrap(), USER_INITIATED);
        assert_eq!(low.join().unwrap(), BACKGROUND);
    });
    assert_eq!(before, class());
}
