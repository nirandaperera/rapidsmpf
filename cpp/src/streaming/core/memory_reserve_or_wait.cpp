/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <coro/sync_wait.hpp>

#include <rapidsmpf/config.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/spill_events.hpp>
#include <rapidsmpf/streaming/core/context.hpp>
#include <rapidsmpf/streaming/core/memory_reserve_or_wait.hpp>
#include <rapidsmpf/utils/misc.hpp>
#include <rapidsmpf/utils/string.hpp>

namespace rapidsmpf::streaming {

namespace {

/**
 * @brief Upper bound on how long a request may keep waiting on spilling past the
 * timeout, as a multiple of the timeout.
 *
 * Normally the wait ends when the request is admitted or a spill frees nothing. This
 * cap only kicks in when spilling keeps going, e.g. a spill function that never
 * returns.
 *
 * The exact value is not critical. If it is too small for an unusually long spill,
 * the result is still correct, just with some extra overbooking.
 */
constexpr int SPILL_WAIT_CAP_FACTOR = 10;

std::optional<Duration> spill_after_from_options(
    config::Options options, Duration timeout
) {
    auto ret = options.get<std::optional<Duration>>(
        "memory_reserve_spill_after", [](auto const& s) -> std::optional<Duration> {
            if (auto val = parse_optional(s); val.has_value()) {
                return parse_duration(val.value());
            }
            return std::nullopt;
        }
    );
    if (ret.has_value()) {
        return ret;
    }
    // Deprecated: asking for room at the timeout.
    if (options.get<bool>("memory_reserve_spill_on_timeout", parse_string<bool>)) {
        return timeout;
    }
    return std::nullopt;
}

/**
 * @brief A side thread that wakes the memory check at a deadline.
 *
 * The memory check is woken by the memory hook when memory may have become available.
 * This covers the deadlines nothing else signals: the progress timeout, the cap on
 * waiting for a spill, and when to ask for a spill. Lives as long as one run of the
 * memory check, which sets the next deadline before each wait.
 */
class WakeTimer {
  public:
    using SteadyClock = std::chrono::steady_clock;

    explicit WakeTimer(std::function<void()> wake)
        : wake_{std::move(wake)}, thread_{[this] { run(); }} {}

    ~WakeTimer() noexcept {
        {
            std::lock_guard const lock(mutex_);
            stop_ = true;
        }
        cv_.notify_one();
        thread_.join();
    }

    WakeTimer(WakeTimer const&) = delete;
    WakeTimer& operator=(WakeTimer const&) = delete;

    /// @brief Wake at @p deadline, replacing the previous deadline. `nullopt` disarms.
    void wake_at(std::optional<SteadyClock::time_point> deadline) {
        {
            std::lock_guard const lock(mutex_);
            deadline_ = deadline;
        }
        cv_.notify_one();
    }

  private:
    void run() {
        std::unique_lock lock(mutex_);
        while (!stop_) {
            if (!deadline_.has_value()) {
                cv_.wait(lock, [&] { return stop_ || deadline_.has_value(); });
                continue;
            }
            auto const deadline = *deadline_;
            if (cv_.wait_until(lock, deadline, [&] {
                    return stop_ || deadline_ != deadline;
                }))
            {
                continue;  // Stopped, or a new deadline.
            }
            deadline_.reset();
            lock.unlock();
            wake_();
            lock.lock();
        }
    }

    std::function<void()> wake_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::optional<SteadyClock::time_point> deadline_;
    bool stop_{false};
    std::thread thread_;  ///< Last, so it starts once the rest is constructed.
};

}  // namespace

MemoryReserveOrWait::MemoryReserveOrWait(
    config::Options options,
    MemoryType mem_type,
    std::shared_ptr<CoroThreadPoolExecutor> executor,
    std::shared_ptr<BufferResource> br
)
    : mem_type_{mem_type},
      executor_{std::move(executor)},
      br_{std::move(br)},
      timeout_{options.get<Duration>("memory_reserve_timeout", parse_duration)},
      spill_after_{spill_after_from_options(options, timeout_)},
      stat_prefix_{"reserve-" + to_lower(to_string(mem_type)) + "-"} {
    RAPIDSMPF_EXPECTS(executor_ != nullptr, "executor cannot be NULL");
    RAPIDSMPF_EXPECTS(br_ != nullptr, "br cannot be NULL");

    // Shared with `br_` and `Context`, see `Context::statistics()`.
    statistics_ = br_->statistics();

    // Woken when memory of `mem_type_` may have become available. Armed while the
    // memory check runs. Throws if another instance already waits on this memory type.
    hook_ = br_->attach_memory_hook(mem_type_, [this] { wake(); });
}

void MemoryReserveOrWait::wake() noexcept {
    // Resumes the memory check on the executor, never on the calling thread, which may
    // be freeing memory or be the wake timer. An event already set absorbs the call.
    if (!wake_event_.is_set()) {
        wake_event_.set(executor_->get());
    }
}

bool MemoryReserveOrWait::idle() const {
    {
        std::lock_guard lock(mutex_);
        if (!periodic_task_running_) {
            return true;
        }
    }
    if (!suspended_.load(std::memory_order_acquire) || wake_event_.is_set()) {
        return false;
    }
    // A spill bumps its generation before it fires the hook.
    if (contains(ADDRESSABLE_MEMORY_TYPES, mem_type_)
        && br_->spill_manager().spill_generation(mem_type_)
               != seen_spill_generation_.load(std::memory_order_acquire))
    {
        return false;
    }
    auto const deadline = next_deadline_.load(std::memory_order_acquire);
    return deadline == Clock::duration::zero()
           || Clock::now().time_since_epoch() < deadline;
}

void MemoryReserveOrWait::record_stat(std::string_view suffix, double value) const {
    if (!statistics_->enabled()) {
        return;
    }
    std::call_once(report_entries_once_, [this] {
        using Formatter = Statistics::Formatter;
        auto entry = [this](std::string_view name, Formatter formatter) {
            auto full = stat_prefix_ + std::string{name};
            statistics_->add_report_entry(
                full, std::vector<std::string>{full}, formatter
            );
        };
        entry("wait-avoided", Formatter::HitRate);
        entry("wait-timeout", Formatter::HitRate);
        entry("waiting-requests", Formatter::Gauge);
        entry("wait-satisfied-time", Formatter::Duration);
        entry("wait-timeout-time", Formatter::Duration);
        entry("request-bytes", Formatter::Bytes);
        entry("overbook-bytes", Formatter::Bytes);
        entry("wait-spill-extended", Formatter::HitRate);
        entry("wait-spill-rescued", Formatter::HitRate);
        entry("wait-spill-extension-time", Formatter::Duration);
    });
    statistics_->add_stat(stat_prefix_ + std::string{suffix}, value);
}

MemoryReserveOrWait::~MemoryReserveOrWait() noexcept {
    coro::sync_wait(shutdown());
    hook_->detach();  // Waits for a call in progress.
}

Actor MemoryReserveOrWait::shutdown() {
    // Move the pending requests and joinable periodic task out under the mutex,
    // then release the lock. Both the queue shutdown and the task await can block
    // or suspend, so they must not run while holding the mutex.
    std::unique_lock lock(mutex_);
    auto reservation_requests = std::move(reservation_requests_);
    auto periodic_memory_check_task =
        std::exchange(periodic_memory_check_task_, std::nullopt);
    lock.unlock();

    // Shut down all request queues so any waiters are unblocked, then wake the
    // periodic task so it sees no requests and exits, and wait for it.
    if (!reservation_requests.empty()) {
        std::vector<Actor> actors;
        for (Request const& request : reservation_requests) {
            actors.push_back(request.queue.shutdown());
        }
        coro_results(co_await coro::when_all(std::move(actors)));
    }
    if (periodic_memory_check_task.has_value()) {
        wake();
        co_await *periodic_memory_check_task;
    }
}

coro::task<MemoryReservation> MemoryReserveOrWait::reserve_or_wait(
    std::size_t size,
    std::int64_t net_memory_delta,
    ReservationContext reservation_context,
    std::optional<Duration> spill_after
) {
    record_stat("request-bytes", static_cast<double>(size));

    // First, check whether the requested memory is immediately available.
    auto [res, _] =
        br_->reserve(mem_type_, size, AllowOverbooking::NO, reservation_context);
    if (res.size() == size) {
        record_stat("wait-avoided", 1);
        co_return std::move(res);
    }
    record_stat("wait-avoided", 0);

    // Use libcoro's queue to track completion of this reservation request.
    // The queue will have at most one item: the fulfilled memory reservation.
    coro::queue<MemoryReservation> request_queue{};

    // Enqueue a reservation request under the mutex.
    std::unique_lock lock(mutex_);
    reservation_requests_.insert(
        Request{
            .size = size,
            .net_memory_delta = net_memory_delta,
            .sequence_number = sequence_counter++,
            .queue = request_queue,
            .reservation_context = reservation_context,
            .submitted_at = Clock::now(),
            .spill_after = spill_after.has_value() ? spill_after : spill_after_
        }
    );
    auto const waiting_requests = reservation_requests_.size();

    // If no periodic memory check task is running, start one.
    std::optional<coro::task<void>> previous_periodic_task;
    if (!periodic_task_running_) {
        // A previous periodic task may exist but is guaranteed to be either already
        // finished or about to finish. This can happen when the last request was
        // extracted and the task is in the process of exiting.
        //
        // We take ownership of that task here and await it below before proceeding,
        // ensuring that at most one periodic task is active at any time.
        previous_periodic_task = std::move(periodic_memory_check_task_);
        periodic_memory_check_task_ = executor_->spawn_joinable(periodic_memory_check());
        // Claim the slot until the task releases it. Armed under the mutex, so a task
        // that is exiting can't disarm it after this.
        periodic_task_running_ = true;
        hook_->arm(true);
    }
    lock.unlock();
    // A new request may fit right away, so have the memory check look.
    wake();

    // Recorded each time a request starts waiting, not sampled over time. The set
    // only grows at the insert above, so the maximum is exact, while the mean is the
    // queue depth seen when a request starts waiting.
    record_stat("waiting-requests", static_cast<double>(waiting_requests));

    // If a previous periodic task existed, wait for it to fully exit before
    // continuing. The await must happen without holding the mutex, otherwise the
    // periodic task could deadlock while trying to acquire the same mutex.
    if (previous_periodic_task.has_value()) {
        co_await *previous_periodic_task;
    }

    // Suspend until our request is fulfilled.
    auto request = co_await request_queue.pop();
    RAPIDSMPF_EXPECTS(
        request.has_value(), "memory reservation failed", std::runtime_error
    );
    co_return std::move(*request);
}

coro::task<std::pair<MemoryReservation, std::size_t>>
MemoryReserveOrWait::reserve_or_wait_or_overbook(
    std::size_t size,
    std::int64_t net_memory_delta,
    ReservationContext reservation_context,
    std::optional<Duration> spill_after
) {
    auto ret = co_await reserve_or_wait(
        size, net_memory_delta, reservation_context, spill_after
    );
    if (ret.size() < size) {
        auto overbooked =
            br_->reserve(mem_type_, size, AllowOverbooking::YES, reservation_context);
        // `reserve()` returns the total overbooking after the reservation, including any
        // already outstanding, so clamp to `size` for the amount this request added.
        auto const added = std::min(size, overbooked.second);
        if (added > 0) {
            record_stat("overbook-bytes", static_cast<double>(added));
        }
        co_return overbooked;
    }
    co_return {std::move(ret), 0};
}

coro::task<MemoryReservation> MemoryReserveOrWait::reserve_or_wait_or_fail(
    std::size_t size,
    std::int64_t net_memory_delta,
    ReservationContext reservation_context,
    std::optional<Duration> spill_after
) {
    auto ret = co_await reserve_or_wait(
        size, net_memory_delta, reservation_context, spill_after
    );
    RAPIDSMPF_EXPECTS(
        ret.size() == size,
        "cannot reserve " + std::string{to_string(mem_type_)} + " memory ("
            + format_nbytes(size) + ")",
        rapidsmpf::reservation_error
    );
    co_return ret;
}

std::size_t MemoryReserveOrWait::size() const noexcept {
    std::lock_guard lock(mutex_);
    return reservation_requests_.size();
}

std::size_t MemoryReserveOrWait::periodic_memory_check_counter() const noexcept {
    return periodic_memory_check_counter_.load(std::memory_order_acquire);
}

std::shared_ptr<CoroThreadPoolExecutor> const&
MemoryReserveOrWait::executor() const noexcept {
    return executor_;
}

std::shared_ptr<BufferResource> const& MemoryReserveOrWait::br() const noexcept {
    return br_;
}

Duration MemoryReserveOrWait::timeout() const noexcept {
    return timeout_;
}

coro::task<void> MemoryReserveOrWait::periodic_memory_check() {
    // Helper that returns the memory available for new reservations, clamped so
    // negative values become zero.
    auto memory_available = [this]() -> std::size_t {
        std::int64_t const ret = br_->memory_available_for_reservation(mem_type_);
        return safe_cast<std::size_t>(std::max(ret, std::int64_t{0}));
    };

    // Helper that returns the subrange of reservation requests with size <= max_size.
    auto eligible_requests = [this](std::size_t max_size)
        -> std::ranges::subrange<std::set<Request>::const_iterator> {
        // Since `reservation_requests_` is sorted by ascending size,
        // upper_bound finds the first element with size > max_size.
        auto last = std::ranges::upper_bound(
            reservation_requests_, max_size, std::less<>{}, &Request::size
        );
        // The range [begin, last) contains all requests with size <= max_size.
        return {reservation_requests_.begin(), last};
    };

    // Helper that pushes a memory reservation into a request's queue **without**
    // waiting on the coroutine.
    auto push_into_queue =
        [this](coro::queue<MemoryReservation>& queue, MemoryReservation res) -> void {
        auto err = executor_->spawn_detached(
            [](coro::queue<MemoryReservation>& queue, MemoryReservation res) -> Actor {
                RAPIDSMPF_EXPECTS(
                    co_await queue.push(std::move(res))
                        == coro::queue_produce_result::produced,
                    "could not push memory reservation"
                );
            }(queue, std::move(res))
        );
        RAPIDSMPF_EXPECTS(err, "cannot spawn push-into-queue task");
    };

    // RAII helper that releases `periodic_task_running_` when this task exits without
    // reaching one of the `co_return` paths below, such as on an exception. Those paths
    // release the flag under the same lock acquisition that observes the empty request
    // set, and dismiss the guard.
    struct RunningFlagGuard {
        MemoryReserveOrWait* self;

        ~RunningFlagGuard() {
            if (self != nullptr) {
                std::lock_guard lock(self->mutex_);
                self->periodic_task_running_ = false;
                self->hook_->arm(false);
            }
        }

        void dismiss() noexcept {
            self = nullptr;
        }
    };

    RunningFlagGuard running_flag_guard{.self = this};

    // Waiting on an in-flight spill.
    //
    // When no request has been admitted for `timeout_`, the smallest request is
    // normally forced through by overbooking. If a spill is running at that moment,
    // it may be about to free enough memory, so instead we keep waiting:
    //
    //  - Only addressable memory types wait, since nothing spills out of disk.
    //  - The wait continues only while a spill of `mem_type_` is in flight. Spills of
    //    other memory types cannot free memory for it. Admission is still checked on
    //    every pass, so memory released meanwhile is used right away.
    //  - Each time a spill completes, the wait continues only if the memory available
    //    for reservation went up. Once a spill frees nothing, the wait is over until
    //    the next admission, even if another spill starts. Under pressure spills run
    //    back to back, and letting the next one reopen the wait would hold every
    //    request until the cap. Availability is signed, so a spill that reduces other
    //    callers' overbooking counts as progress even while it stays below zero.
    //  - When the spill ends, one more admission pass runs before giving up, so the
    //    memory it freed is not missed.
    //  - The extension beyond the timeout is capped, see `SPILL_WAIT_CAP_FACTOR`.
    //
    // Most spills target zero headroom, so a spill on its own rarely frees enough to
    // admit a waiting request. It brings the availability back up, and the request is
    // then usually admitted by a reservation released during the extension, or by a
    // spill that frees more than it was asked for, since spilling works in whole
    // buffers. That is why the progress rule counts any gain, even below zero.
    //
    // By default nothing is spilled from here, this only declines to give up during a
    // spill that someone else started. A request with `spill_after` asks the spill
    // manager for room for the smallest pending request once the window has waited
    // that long, and the wait continues until the spill thread has handled that
    // request, whatever other spills free meanwhile. Then the progress rule above
    // decides as for any other spill.
    //
    // Waiting
    // -------
    // Between passes the task waits on `wake_event_` instead of polling. It is woken
    // by the memory hook (memory of `mem_type_` freed or released, its limit changed,
    // a spill of it completed or a requested round handled), by a new request, by
    // shutdown, and by `timer` at the next deadline: the timeout, the spill wait cap,
    // or when to ask for a spill. The event is reset right after waking and before
    // anything is read, so a wake-up during a pass is never lost.
    SpillManager::HeadroomRequester headroom_requester;
    std::array const headroom_mem_types{mem_type_};
    bool const spillable = contains(ADDRESSABLE_MEMORY_TYPES, mem_type_);
    auto& spill_manager = br_->spill_manager();
    WakeTimer timer{[this] { wake(); }};

    // The smallest pending request and the shortest spill delay of the pending
    // requests.
    struct Pending {
        std::size_t size{0};
        ReservationContext trigger{};
        std::optional<Duration> spill_after{};
    };

    auto pending = [this]() -> Pending {
        std::lock_guard lock(mutex_);
        Pending ret;
        if (reservation_requests_.empty()) {
            return ret;
        }
        ret.size = reservation_requests_.begin()->size;
        ret.trigger = reservation_requests_.begin()->reservation_context;
        for (auto const& request : reservation_requests_) {
            if (request.spill_after.has_value()) {
                ret.spill_after = ret.spill_after.has_value()
                                      ? std::min(*ret.spill_after, *request.spill_after)
                                      : *request.spill_after;
            }
        }
        return ret;
    };

    while (true) {
        auto last_reservation_success = Clock::now();
        headroom_requester.reset();
        // When this wait window was first extended, for the statistics.
        std::optional<Clock::time_point> extended_at;
        // Take one more admission pass once the spill ends.
        bool recheck_after_spill{false};
        // A completed spill freed nothing. Final until the next admission.
        bool spill_stalled{false};
        // Spill count and available memory when progress was last judged.
        std::uint64_t extend_generation{0};
        std::int64_t extend_available{0};
        // Headroom was requested in this window, see `Request::spill_after`.
        bool headroom_requested{false};
        // The last pass kept waiting on a spill past the timeout.
        bool waiting_on_spill{false};

        // The next time a pass must run even if nothing wakes the task.
        // `last_reservation_success` plus @p d.
        auto after_success = [&](Duration d) -> Clock::time_point {
            return last_reservation_success
                   + std::chrono::duration_cast<Clock::duration>(d);
        };
        auto next_deadline = [&]() -> Clock::time_point {
            auto deadline = waiting_on_spill
                                ? after_success((1 + SPILL_WAIT_CAP_FACTOR) * timeout_)
                                : after_success(timeout_);
            if (auto const spill_after = pending().spill_after;
                spillable && spill_after.has_value())
            {
                auto const at = after_success(*spill_after);
                if (at > Clock::now()) {
                    deadline = std::min(deadline, at);
                } else if (auto const retry = headroom_requester.retry_at();
                           retry.has_value())
                {
                    deadline = std::min(
                        deadline,
                        Clock::now()
                            + std::chrono::duration_cast<Clock::duration>(
                                *retry - std::chrono::steady_clock::now()
                            )
                    );
                }
            }
            return deadline;
        };

        while (true) {
            // Exit if no more pending requests remain.
            {
                std::unique_lock lock(mutex_);
                if (reservation_requests_.empty()) {
                    periodic_task_running_ = false;
                    hook_->arm(false);
                    running_flag_guard.dismiss();
                    co_return;
                }
            }
            periodic_memory_check_counter_.fetch_add(1, std::memory_order_acq_rel);

            // Sleep until something may have changed or the next deadline.
            auto const deadline = next_deadline();
            next_deadline_.store(deadline.time_since_epoch(), std::memory_order_release);
            timer.wake_at(
                std::chrono::steady_clock::now()
                + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                    deadline - Clock::now()
                )
            );
            suspended_.store(true, std::memory_order_release);
            co_await wake_event_;
            suspended_.store(false, std::memory_order_release);
            wake_event_.reset();
            if (spillable) {
                seen_spill_generation_.store(
                    spill_manager.spill_generation(mem_type_), std::memory_order_release
                );
            }

            auto const now = Clock::now();
            // Ask for room for the smallest request once the window has waited
            // `spill_after`.
            if (auto const p = pending();
                spillable && p.spill_after.has_value()
                && now - last_reservation_success >= *p.spill_after)
            {
                if (spill_manager.periodic_spill_check().has_value()) {
                    // The requester dedups pending rounds and backs off after a sweep
                    // that found nothing to spill, so it is fine to call on every pass.
                    if (headroom_requester.request(
                            spill_manager,
                            safe_cast<std::int64_t>(p.size),
                            headroom_mem_types,
                            p.trigger
                        ))
                    {
                        headroom_requested = true;
                        // Take an admission pass even if the spill is already done
                        // when the checks below run.
                        recheck_after_spill = true;
                    }
                } else if (!headroom_requested) {
                    // No spill thread: spill here, once per window. This holds an
                    // executor thread for the duration of the spill.
                    headroom_requested = true;
                    spill_manager.spill_to_make_headroom(
                        safe_cast<std::int64_t>(p.size),
                        mem_type_,
                        {.reason = SpillReason::HEADROOM_REQUEST, .trigger = p.trigger}
                    );
                }
            }
            waiting_on_spill = false;
            if (now - last_reservation_success > timeout_) {
                if (extended_at.has_value() && !spill_stalled) {
                    if (auto const generation = spill_manager.spill_generation(mem_type_);
                        generation != extend_generation)
                    {
                        // A spill completed, check that it freed memory.
                        auto const available =
                            br_->memory_available_for_reservation(mem_type_);
                        spill_stalled = available <= extend_available;
                        extend_generation = generation;
                        extend_available = available;
                    }
                }
                // Two reasons to keep waiting, and neither implies the other:
                //  - A spill of `mem_type_` is running, whoever started it, and none
                //    that completed has stalled.
                //  - The round requested in this window has not been handled. That
                //    includes the time before the spill thread takes it, when nothing
                //    may be spilling yet, and a stall of another spill does not end it.
                bool const headroom_pending = headroom_requester.is_pending();
                bool const keep_waiting =
                    spillable
                    && now - last_reservation_success
                           <= (1 + SPILL_WAIT_CAP_FACTOR) * timeout_
                    && ((spill_manager.spilling_now(mem_type_) && !spill_stalled)
                        || headroom_pending);

                if (keep_waiting) {
                    if (!extended_at.has_value()) {
                        extended_at = now;
                        extend_generation = spill_manager.spill_generation(mem_type_);
                        extend_available =
                            br_->memory_available_for_reservation(mem_type_);
                    }
                    recheck_after_spill = true;
                    // Woken by the spill's end, the handled round, or the cap.
                    waiting_on_spill = true;
                } else if (recheck_after_spill) {
                    recheck_after_spill = false;
                    // Give up on the next pass unless this one admits a request.
                    wake_event_.set();
                } else if (extended_at.has_value()) {
                    // Extended and still timed out, so the wait was spent for nothing.
                    record_stat("wait-spill-extended", 1);
                    record_stat("wait-spill-rescued", 0);
                    record_stat(
                        "wait-spill-extension-time", Duration{now - *extended_at}.count()
                    );

                    // This is the only way out of the while-loop that doesn't shutdown
                    // the periodic memory check.
                    break;
                } else {
                    record_stat("wait-spill-extended", 0);
                    break;
                }
            }
            auto const max_size = memory_available();

            // Find the request with the smallest net_memory_delta that fits
            // into the currently available memory.
            std::unique_lock lock(mutex_);
            auto eligibles = eligible_requests(max_size);
            if (eligibles.empty()) {
                // Nothing currently fits. Preserve resident data while ordinary
                // admission waits for a reservation release; the timeout path
                // below remains responsible for bounded progress.
                continue;  // No eligible requests.
            }

            auto it = std::ranges::min_element(
                eligibles, std::less<>{}, &Request::net_memory_delta
            );

            // Try to reserve memory for the selected request.
            auto [res, _] = br_->reserve(
                mem_type_, it->size, AllowOverbooking::NO, it->reservation_context
            );
            if (res.size() == 0) {
                continue;  // Memory is no longer available.
            }

            // Extract the selected request and push the reservation into its queue.
            Request request = reservation_requests_.extract(it).value();
            lock.unlock();
            last_reservation_success = Clock::now();
            spill_stalled = false;
            recheck_after_spill = false;
            headroom_requested = false;
            headroom_requester.reset();

            if (extended_at.has_value()) {
                // Admitted during an extension, which is the case the extension exists
                // for: without it this request would have overbooked instead.
                record_stat("wait-spill-extended", 1);
                record_stat("wait-spill-rescued", 1);
                record_stat(
                    "wait-spill-extension-time",
                    Duration{last_reservation_success - *extended_at}.count()
                );
                extended_at.reset();
            }

            // Satisfied without forcing progress. The memory came from a reservation
            // release, or from a spill if the request was in a spill extension.
            record_stat("wait-timeout", 0);
            record_stat(
                "wait-satisfied-time",
                Duration{last_reservation_success - request.submitted_at}.count()
            );

            push_into_queue(request.queue, std::move(res));
            // Another request may fit too, so take another pass right away. No one
            // else waits on the event, so this resumes nothing.
            wake_event_.set();
        }

        // Reaching this point means we hit the timeout. Force bounded progress by
        // selecting among the smallest pending requests, preferring the one with the
        // smallest net_memory_delta. Do not spill queued data here: callers that
        // permit overbooking receive the zero-size reservation below and decide how
        // to proceed, while non-overbooking callers retain the existing failure path.
        std::unique_lock lock(mutex_);
        if (reservation_requests_.empty()) {
            periodic_task_running_ = false;
            hook_->arm(false);
            running_flag_guard.dismiss();
            co_return;
        }

        // The set is sorted by size (ascending). First, find the smallest size.
        auto first = reservation_requests_.begin();
        auto const smallest_size = first->size;

        // Consider all requests with that size.
        auto same_size_end = std::ranges::upper_bound(
            reservation_requests_, smallest_size, std::less<>{}, &Request::size
        );

        // Among the smallest requests, pick the one with the smallest
        // net_memory_delta. If multiple requests tie, we pick the oldest one,
        // since the set is ordered by size and then sequence_number (ascending).
        auto it = std::ranges::min_element(
            std::ranges::subrange(first, same_size_end),
            std::less<>{},
            &Request::net_memory_delta
        );

        Request request = reservation_requests_.extract(it).value();
        lock.unlock();

        // Reserve memory and accept a zero-size result if it does not fit into the
        // currently available memory.
        auto [res, _] = br_->reserve(
            mem_type_, request.size, AllowOverbooking::NO, request.reservation_context
        );

        // Forced progress: this request ran out the timeout rather than being admitted
        // by a reservation release. Whether the forced attempt then found memory is
        // visible as the `overbook-bytes` count, which only moves when it did not.
        record_stat("wait-timeout", 1);
        record_stat(
            "wait-timeout-time", Duration{Clock::now() - request.submitted_at}.count()
        );

        push_into_queue(request.queue, std::move(res));
        // Start the next window with a pass.
        wake_event_.set();
    }
}

coro::task<MemoryReservation> reserve_memory(
    std::shared_ptr<Context> ctx,
    std::size_t size,
    std::int64_t net_memory_delta,
    MemoryType mem_type,
    std::optional<AllowOverbooking> allow_overbooking,
    ReservationContext reservation_context
) {
    // If allow_overbooking is not specified, get it from the configuration options.
    if (!allow_overbooking.has_value()) {
        bool const allow_overbook_default =
            ctx->options().get<bool>("allow_overbooking_by_default", parse_string<bool>);
        allow_overbooking =
            allow_overbook_default ? AllowOverbooking::YES : AllowOverbooking::NO;
    }

    // Reserve memory based on the overbooking policy.
    if (allow_overbooking.value() == AllowOverbooking::YES) {
        auto [res, _] = co_await ctx->memory(mem_type)->reserve_or_wait_or_overbook(
            size, net_memory_delta, reservation_context
        );
        co_return std::move(res);
    } else {
        co_return co_await ctx->memory(mem_type)->reserve_or_wait_or_fail(
            size, net_memory_delta, reservation_context
        );
    }
}

}  // namespace rapidsmpf::streaming
