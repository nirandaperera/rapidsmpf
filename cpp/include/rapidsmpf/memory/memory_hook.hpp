/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <atomic>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <utility>

#include <rapidsmpf/error.hpp>

namespace rapidsmpf {

/**
 * @brief A callback fired when the memory available for reservation of one memory type
 * may have gone up, see `BufferResource::attach_memory_hook()`.
 *
 * A buffer resource holds one per memory type, by `std::shared_ptr`, and shares it with
 * the memory resource of that type, so firing stays safe after the buffer resource is
 * gone. It is fired on the hot free path (`RmmResourceAdaptorImpl::deallocate`) and on
 * reservation releases. While not armed, firing costs one fence and one atomic load.
 * While armed, the callback is called under the hook's mutex, so `detach()` waits for a
 * call in progress and the callback may refer to its owner until it is detached.
 */
class MemoryHook {
  public:
    /**
     * @brief Attach @p callback.
     *
     * @param callback Called when memory may have become available. Must be cheap, must
     * not block, and must not allocate or free memory of the buffer resource.
     *
     * @throws std::logic_error if a callback is already attached.
     */
    void attach(std::function<void()> callback) {
        std::lock_guard const lock(mutex_);
        RAPIDSMPF_EXPECTS(
            !callback_,
            "a memory hook is already attached for this memory type",
            std::logic_error
        );
        callback_ = std::move(callback);
    }

    /// @brief Disarm and detach the callback. Waits for a call in progress. Idempotent.
    void detach() noexcept {
        armed_.store(false, std::memory_order_seq_cst);
        std::lock_guard const lock(mutex_);
        callback_ = nullptr;
    }

    /**
     * @brief Arm or disarm the callback. Only an armed callback is called.
     *
     * Arm before reading the memory available, so a change after the read calls the
     * callback.
     *
     * @param armed Whether to arm.
     */
    void arm(bool armed) noexcept {
        armed_.store(armed, std::memory_order_seq_cst);
        // Order the store before whatever the caller reads next (the memory counts), so
        // either the caller sees a change or the change's `fire()` sees the hook armed.
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }

    /// @brief Call the callback if it is armed.
    void fire() noexcept {
        // Order the caller's change (a free, a release) before the armed check.
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (!armed_.load(std::memory_order_relaxed)) {
            return;
        }
        std::lock_guard const lock(mutex_);
        if (callback_) {
            callback_();
        }
    }

  private:
    std::atomic<bool> armed_{false};
    std::mutex mutex_;
    std::function<void()> callback_;
};

}  // namespace rapidsmpf
