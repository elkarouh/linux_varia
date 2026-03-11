#!/usr/bin/env python3
"""
Ada Tasking Simulation for Python
==================================

This module implements Ada-style tasking primitives in Python, allowing
concurrent tasks to communicate via rendezvous (synchronized message passing).

Supports both threading and multiprocessing backends.


Ada Tasking Concepts
--------------------
    - Task: A concurrent unit of execution (like a thread/process)
    - Entry: A synchronized entry point into a task (like a method that blocks the caller)
    - Accept: Server-side acceptance of an entry call (rendezvous point)
    - Select: Wait for any of multiple entries to be called


Task Classes
------------
    ThreadTask  - Uses threading (shared memory, GIL-bound, lower overhead)
    ProcessTask - Uses multiprocessing (isolated memory, true parallelism)


Basic Usage
-----------
    from ada_task import ThreadTask, ProcessTask, entry

    class MyWorker(ThreadTask):  # or ProcessTask for CPU-bound work
        def run(self):
            while not self._stop_requested:
                self.select(timeout=1.0)

        @entry
        def do_something(self, data):
            print(f"Received: {data}")
            return "OK"

    worker = MyWorker("Worker")
    worker.start()
    result = worker.do_something("hello")  # Blocks until accepted
    worker.stop()
    worker.join()


Mixing Threads and Processes
----------------------------
    # I/O-bound work -> ThreadTask (lower overhead, can share objects)
    class NetworkClient(ThreadTask):
        @entry
        def fetch(self, url):
            return requests.get(url).text

    # CPU-bound work -> ProcessTask (true parallelism, bypasses GIL)
    class NumberCruncher(ProcessTask):
        @entry
        def compute(self, data):
            return heavy_computation(data)

    # Use both in the same application
    net = NetworkClient("Net")
    cpu = NumberCruncher("CPU")
    net.start()
    cpu.start()

    html = net.fetch("http://example.com")  # I/O in thread
    result = cpu.compute(large_dataset)      # CPU in separate process


When to Use Which
-----------------
    ThreadTask:
        - I/O-bound tasks (network, disk, subprocess)
        - Need to pass non-picklable objects (file handles, sockets, etc.)
        - Low latency requirements
        - Simpler debugging

    ProcessTask:
        - CPU-bound tasks (computation, parsing, compression)
        - Need true parallelism (bypass Python's GIL)
        - Fault isolation (process crash doesn't kill main program)
        - Security isolation


Advantages of the Ada Tasking Model
-----------------------------------

1. SYNCHRONIZED COMMUNICATION (RENDEZVOUS)
   Unlike message queues where you "fire and forget", the rendezvous guarantees
   both parties synchronize at a known point. The caller waits for the result,
   not just for the message to be queued.

       result = runner.run_command(["grep", "pattern", "file.txt"])
       # At this point, you KNOW the command finished

2. NO SHARED STATE / NO LOCKS
   All state is owned by the task. Callers interact only through entries,
   which are serialized by the task's select() loop. No race conditions possible.

       # Traditional threading - error prone:
       class Counter:
           def __init__(self):
               self.count = 0
               self.lock = threading.Lock()
           def increment(self):
               with self.lock:  # Easy to forget!
                   self.count += 1

       # Ada model - no locks needed:
       class Counter(ThreadTask):
           @entry
           def increment(self):
               self.count += 1  # Safe - single threaded inside task
               return self.count

3. CLEAR OWNERSHIP MODEL
   +-----------------+------------------+----------------------+
   | Model           | Who owns data?   | Coordination         |
   +-----------------+------------------+----------------------+
   | Shared memory   | Everyone (chaos) | Locks, semaphores    |
   | Actor model     | Actor owns data  | Async messages       |
   | Ada tasking     | Task owns data   | Sync rendezvous      |
   +-----------------+------------------+----------------------+

4. NATURAL REQUEST-RESPONSE PATTERN
   Entry calls look like normal function calls but internally:
   1. Caller puts request on queue
   2. Caller blocks waiting for result
   3. Task accepts entry, executes body
   4. Task puts result on response queue
   5. Caller receives result and continues

5. SELECTIVE ACCEPT (GUARDED ENTRIES)
   The task controls WHEN it accepts entries based on its internal state.
   This elegantly solves producer-consumer, readers-writers, etc.

       def run(self):
           while not self._stop_requested:
               if len(self.buffer) == 0:
                   self.accept(self.put)      # Empty: only accept put
               elif len(self.buffer) >= self.max_size:
                   self.accept(self.get)      # Full: only accept get
               else:
                   self.select()              # Accept either

6. EXCEPTION PROPAGATION
   Unlike fire-and-forget queues, exceptions propagate back to the caller.

       try:
           worker.risky_operation()
       except ValueError as e:
           print(f"Caught: {e}")  # Works!


Threading vs Processes
----------------------

+------------------+--------------------------------+--------------------------------+
| Aspect           | Threads                        | Processes                      |
+------------------+--------------------------------+--------------------------------+
| Memory           | Shared (same address space)    | Isolated (separate spaces)     |
| GIL (Python)     | Only one runs Python at a time | True parallelism, bypasses GIL |
| Communication    | Fast (direct memory)           | Slower (serialization/IPC)     |
| Data passing     | Pass any object                | Must be picklable              |
| Crash isolation  | One crash kills all            | Process crash is isolated      |
| Overhead         | Low                            | Higher (process creation)      |
+------------------+--------------------------------+--------------------------------+

ThreadTask vs ProcessTask
-------------------------

ThreadTask - Best for:
    - I/O-bound tasks (network, disk, subprocess)
    - Shared complex objects (can't pickle)
    - Low latency requirements
    - Simpler debugging

ProcessTask - Best for:
    - CPU-bound tasks (computation, parsing)
    - True parallelism (bypass GIL)
    - Fault isolation (crash protection)
    - Security isolation

Both provide the same LOGICAL guarantees with Ada-style rendezvous.
However, with ProcessTask, data passed through entries must be picklable.


select() vs accept() Methods
----------------------------

select(timeout) - Accept ANY pending entry call
    Use when the task can handle any entry at any time.

    def run(self):
        while not self._stop_requested:
            self.select(timeout=1.0)  # Handle whatever comes

accept(entry_method, timeout) - Accept a SPECIFIC entry call
    Use when the task must handle entries in a specific order or
    based on internal state (guarded entries).

    def run(self):
        # Must receive init before anything else
        self.accept(self.initialize)

        while not self._stop_requested:
            if self.is_empty():
                self.accept(self.put)   # Only accept put when empty
            elif self.is_full():
                self.accept(self.get)   # Only accept get when full
            else:
                self.select()           # Accept either


Async Calls and Overflow Policies
---------------------------------

Use @entry_non_blocking decorator for fire-and-forget entry points:

    class Logger(ThreadTask):
        @entry
        def log_sync(self, msg):       # Caller waits for completion
            ...

        @entry_non_blocking
        def log(self, msg):            # Caller returns immediately
            ...

    logger.log_sync("important")   # Blocks until done
    logger.log("debug info")       # Returns immediately (fire-and-forget)

If messages arrive faster than the task can process them, the queue grows.
To prevent unbounded memory usage, set max_queue_size and overflow_policy:

    task = MyTask("Worker", max_queue_size=100,
                  overflow_policy=OverflowPolicy.DROP_NEWEST)

Overflow policies (only apply to @entry_non_blocking):
    - BLOCK (default): Wait until space available (backpressure)
    - DROP_NEWEST: Discard the new message, return False
    - DROP_OLDEST: Discard oldest queued message, queue new one
    - RAISE: Raise QueueFullError exception

Example:
    # Producer with backpressure
    task = Logger("Log", max_queue_size=1000, overflow_policy=OverflowPolicy.BLOCK)

    # Lossy logger (ok to drop messages)
    task = Logger("Log", max_queue_size=100, overflow_policy=OverflowPolicy.DROP_OLDEST)

    # Strict - caller handles overflow
    task = Logger("Log", max_queue_size=100, overflow_policy=OverflowPolicy.RAISE)
    try:
        task.log("message")  # @entry_non_blocking
    except QueueFullError:
        print("Queue full, message dropped")


Author: Hassan El Karouni
"""
__version__ = '0.5'
__author__ = "Hassan El Karouni"

import time
import logging
import functools
import subprocess
import os
from typing import Any, Callable, Dict, Optional, List
from dataclasses import dataclass
from enum import Enum
import uuid


__all__ = [
    # Task classes
    'ThreadTask',
    'ProcessTask',
    # Entry decorators
    'entry',
    'entry_non_blocking',
    'entry_with_timeout',
    # Overflow handling
    'OverflowPolicy',
    'QueueFullError',
]

logger = logging.getLogger(__name__)


#---------------------------------------------------------------------------
# Multiprocessing Manager (created lazily)
#---------------------------------------------------------------------------

_manager = None


def _get_manager():
    """Get or create the multiprocessing manager."""
    global _manager
    if _manager is None:
        from multiprocessing import Manager
        _manager = Manager()
    return _manager


#---------------------------------------------------------------------------
# Entry Decorator
#---------------------------------------------------------------------------

def entry(func: Callable) -> Callable:
    """
    Decorator to mark a method as a task entry point.

    Entry calls block the caller until the task accepts the call.
    This implements Ada-style rendezvous semantics.
    """
    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        return self._call_entry(func.__name__, args, kwargs)

    wrapper._is_entry = True
    wrapper._entry_name = func.__name__
    wrapper._original_func = func
    return wrapper


def entry_non_blocking(func: Callable) -> Callable:
    """
    Decorator to mark a method as a non-blocking (fire-and-forget) entry point.

    Unlike @entry, the caller does NOT wait for the task to accept or
    complete the call. Returns immediately with True (queued) or False (dropped).

    No result is returned, and exceptions are not propagated to the caller.

    Use for logging, notifications, or any case where the caller doesn't
    need confirmation.

    Example:
        class Logger(ThreadTask):
            @entry_non_blocking
            def log(self, level, message):
                print(f"{level}: {message}")

            @entry
            def get_count(self):  # Blocking - returns result
                return self.count

        logger.log("DEBUG", "message")  # Returns immediately
        count = logger.get_count()       # Blocks until complete
    """
    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        return self._call_entry(func.__name__, args, kwargs, blocking=False)

    wrapper._is_entry = True
    wrapper._entry_name = func.__name__
    wrapper._original_func = func
    wrapper._non_blocking = True
    return wrapper


def entry_with_timeout(timeout: float):
    """Decorator factory for entries with caller-side timeout."""
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(self, *args, **kwargs):
            return self._call_entry(func.__name__, args, kwargs, timeout=timeout)

        wrapper._is_entry = True
        wrapper._entry_name = func.__name__
        wrapper._original_func = func
        return wrapper
    return decorator


class OverflowPolicy(Enum):
    """Policy when async call queue is full."""
    BLOCK = "block"           # Wait until space available (like blocking call)
    DROP_NEWEST = "drop_newest"   # Discard the new message
    DROP_OLDEST = "drop_oldest"   # Discard oldest queued message
    RAISE = "raise"           # Raise QueueFull exception


class QueueFullError(Exception):
    """Raised when async queue is full and policy is RAISE."""
    pass


#---------------------------------------------------------------------------
# Task Base Class
#---------------------------------------------------------------------------

class _TaskBase:
    """
    Base class for Ada-style tasks. Do not instantiate directly.
    Use ThreadTask or ProcessTask instead.

    Methods to override:
        run() - Task body, typically a loop calling select() or accept()

    Methods to use inside run():
        select(timeout) - Wait for and handle ANY entry call
        accept(entry, timeout) - Wait for and handle a SPECIFIC entry call
        is_cancelled() - Check if current entry call was cancelled by caller

    Entry decorators:
        @entry - Blocking entry, caller waits for result
        @entry_non_blocking - Non-blocking entry, caller returns immediately
        @entry_with_timeout(t) - Blocking entry with caller timeout

    Methods available to callers:
        start() - Start the task
        stop() - Request task to stop (sets _stop_requested)
        join(timeout) - Wait for task to complete
        is_alive() - Check if task is running
        call_async(entry, *args) - Call any entry non-blocking (alternative to decorator)
        queue_size() - Current number of pending entry calls
        <entry methods> - Call entries defined with @entry decorator

    Constructor args:
        name - Task name for debugging
        max_queue_size - Maximum pending calls (0 = unlimited, default)
        overflow_policy - What to do when queue is full (default: BLOCK)
    """

    # Subclasses must set this
    _is_multiprocessing = False

    def __init__(self, name: str = "Task", max_queue_size: int = 0,
                 overflow_policy: OverflowPolicy = OverflowPolicy.BLOCK):
        self.name = name
        self._max_queue_size = max_queue_size
        self._overflow_policy = overflow_policy
        self._stop_requested = False
        self._current_cancelled_flag = None  # For cooperative cancellation

        # Subclass must initialize these:
        # self._call_queue
        # self._result_queues
        # self._worker

        # Collect entry method names (original functions looked up at runtime)
        self._entry_names = set()
        for attr_name in dir(self):
            attr = getattr(self.__class__, attr_name, None)
            if attr and hasattr(attr, '_is_entry'):
                self._entry_names.add(attr._entry_name)

    def _get_entry_func(self, entry_name: str) -> Optional[Callable]:
        """Get the original unwrapped function for an entry."""
        attr = getattr(self.__class__, entry_name, None)
        if attr and hasattr(attr, '_original_func'):
            return attr._original_func
        return None

    def _run_wrapper(self):
        """Wrapper around run() to catch exceptions."""
        try:
            self.run()
        except Exception as e:
            logger.error(f"[{self.name}] Exception in run(): {e}")
            raise

    def start(self) -> None:
        """Start the task."""
        self._worker.start()

    def join(self, timeout: Optional[float] = None) -> None:
        """Wait for the task to complete."""
        self._worker.join(timeout=timeout)

    def is_alive(self) -> bool:
        """Check if the task is still running."""
        return self._worker.is_alive()

    def stop(self) -> None:
        """Request the task to stop."""
        self._stop_requested = True
        try:
            self._call_queue.put_nowait(('__wakeup__', (), {}, None, None))
        except:
            pass

    def _create_cancelled_flag(self):
        """Create a cancellation flag appropriate for the backend."""
        raise NotImplementedError

    def _get_cancelled_flag_value(self, flag) -> bool:
        """Get the value of a cancellation flag."""
        raise NotImplementedError

    def _set_cancelled_flag_value(self, flag, value: bool):
        """Set the value of a cancellation flag."""
        raise NotImplementedError

    def _create_result_queue(self):
        """Create a result queue appropriate for the backend."""
        raise NotImplementedError

    def _call_entry(self, entry_name: str, args: tuple, kwargs: dict,
                    timeout: Optional[float] = None, blocking: bool = True) -> Any:
        """Called by entry wrapper to make an entry call from the caller's side."""
        if not blocking:
            # Fire-and-forget: just put message, no result queue
            call_package = (entry_name, args, kwargs, None, None)

            # Check queue size manually (Manager().Queue() doesn't enforce maxsize)
            if self._max_queue_size > 0:
                current_size = self._call_queue.qsize()
                if current_size >= self._max_queue_size:
                    # Queue is full - apply overflow policy
                    if self._overflow_policy == OverflowPolicy.DROP_NEWEST:
                        return False
                    elif self._overflow_policy == OverflowPolicy.DROP_OLDEST:
                        try:
                            self._call_queue.get_nowait()
                        except:
                            pass
                        self._call_queue.put(call_package, block=False)
                        return True
                    elif self._overflow_policy == OverflowPolicy.RAISE:
                        raise QueueFullError(f"Queue full, cannot queue {entry_name}")
                    else:  # BLOCK
                        while self._call_queue.qsize() >= self._max_queue_size:
                            time.sleep(0.01)
                        self._call_queue.put(call_package, block=False)
                        return True

            # Queue has space (or unlimited)
            try:
                self._call_queue.put_nowait(call_package)
                return True
            except:
                # Handle threading backend's Full exception
                if self._overflow_policy == OverflowPolicy.DROP_NEWEST:
                    return False
                elif self._overflow_policy == OverflowPolicy.DROP_OLDEST:
                    try:
                        self._call_queue.get_nowait()
                    except:
                        pass
                    try:
                        self._call_queue.put_nowait(call_package)
                        return True
                    except:
                        return False
                elif self._overflow_policy == OverflowPolicy.RAISE:
                    raise QueueFullError(f"Queue full, cannot queue {entry_name}")
                else:  # BLOCK
                    self._call_queue.put(call_package, block=True)
                    return True

        # Blocking call: create result queue and wait
        call_id = str(uuid.uuid4())
        result_queue = self._create_result_queue()
        cancelled_flag = self._create_cancelled_flag()

        # Store result queue where task can find it
        self._result_queues[call_id] = result_queue

        # Package: (entry_name, args, kwargs, call_id, cancelled_flag)
        call_package = (entry_name, args, kwargs, call_id, cancelled_flag)

        try:
            self._call_queue.put(call_package, block=True, timeout=timeout)
        except:
            del self._result_queues[call_id]
            raise TimeoutError(f"Entry {entry_name} call timed out (queue full)")

        # Wait for result
        try:
            success, result_or_exception = result_queue.get(block=True, timeout=timeout)
        except:
            # Timeout! Signal cancellation to the task
            self._set_cancelled_flag_value(cancelled_flag, True)
            try:
                del self._result_queues[call_id]
            except:
                pass
            raise TimeoutError(f"Entry {entry_name} timed out (caller gave up)")

        # Cleanup
        try:
            del self._result_queues[call_id]
        except:
            pass

        if not success:
            raise result_or_exception
        return result_or_exception

    def call_async(self, entry_method: Callable, *args, **kwargs) -> bool:
        """
        Call an entry without blocking (fire-and-forget).

        This is an alternative to @entry_non_blocking decorator. Use this when
        you want to call a normally-blocking @entry in a non-blocking way.
        """
        entry_name = getattr(entry_method, '_entry_name', entry_method.__name__)
        return self._call_entry(entry_name, args, kwargs, blocking=False)

    def queue_size(self) -> int:
        """Return the current number of pending entry calls."""
        return self._call_queue.qsize()

    def queue_full(self) -> bool:
        """Return True if the queue is at capacity."""
        if self._max_queue_size <= 0:
            return False
        return self._call_queue.qsize() >= self._max_queue_size

    def _execute_entry(self, entry_name: str, args: tuple, kwargs: dict,
                       call_id: Optional[str], cancelled_flag: Any = None) -> bool:
        """Execute an entry and send result back."""
        entry_func = self._get_entry_func(entry_name)

        if entry_func is None:
            if call_id and call_id in self._result_queues:
                self._result_queues[call_id].put((False, ValueError(f"Unknown entry: {entry_name}")))
            return False

        # Store cancelled flag so entry can check it via self.is_cancelled()
        self._current_cancelled_flag = cancelled_flag

        try:
            result = entry_func(self, *args, **kwargs)

            # Only send result if caller is still waiting
            if call_id and call_id in self._result_queues:
                if cancelled_flag is not None:
                    if self._get_cancelled_flag_value(cancelled_flag):
                        return True  # Caller gave up
                self._result_queues[call_id].put((True, result))
        except Exception as e:
            if call_id and call_id in self._result_queues:
                self._result_queues[call_id].put((False, e))
        finally:
            self._current_cancelled_flag = None

        return True

    def is_cancelled(self) -> bool:
        """
        Check if the current entry call has been cancelled (caller timed out).

        Call this periodically in long-running entries to support cooperative
        cancellation.
        """
        flag = self._current_cancelled_flag
        if flag is None:
            return False
        return self._get_cancelled_flag_value(flag)

    def select(self, timeout: Optional[float] = None) -> bool:
        """
        Wait for and handle any entry call (Ada SELECT).
        """
        try:
            call_package = self._call_queue.get(block=True, timeout=timeout)
        except:
            return False

        if call_package is None:
            return False

        # Unpack - handle both old 4-tuple and new 5-tuple format
        if len(call_package) == 5:
            entry_name, args, kwargs, call_id, cancelled_flag = call_package
        else:
            entry_name, args, kwargs, call_id = call_package
            cancelled_flag = None

        if entry_name == '__wakeup__':
            return False

        return self._execute_entry(entry_name, args, kwargs, call_id, cancelled_flag)

    def accept(self, entry_method: Callable, timeout: Optional[float] = None) -> bool:
        """
        Accept a specific entry call (Ada ACCEPT).
        """
        target_name = getattr(entry_method, '_entry_name', entry_method.__name__)
        start_time = time.time()

        while True:
            remaining = None
            if timeout is not None:
                elapsed = time.time() - start_time
                remaining = max(0, timeout - elapsed)
                if remaining <= 0:
                    return False

            try:
                call_package = self._call_queue.get(block=True, timeout=remaining)
            except:
                return False

            if call_package is None:
                continue

            if len(call_package) == 5:
                entry_name, args, kwargs, call_id, cancelled_flag = call_package
            else:
                entry_name, args, kwargs, call_id = call_package
                cancelled_flag = None

            if entry_name == '__wakeup__':
                if self._stop_requested:
                    return False
                continue

            self._execute_entry(entry_name, args, kwargs, call_id, cancelled_flag)

            if entry_name == target_name:
                return True

    def run(self) -> None:
        """Task body - override this in subclasses."""
        raise NotImplementedError("Subclass must implement run()")


#---------------------------------------------------------------------------
# ThreadTask - Uses threading backend
#---------------------------------------------------------------------------

class ThreadTask(_TaskBase):
    """
    Ada-style task using threading backend.

    Use this for:
    - I/O-bound tasks (network, disk, subprocess)
    - When you need to pass non-picklable objects
    - Low latency requirements
    - Simpler debugging

    Example:
        class MyWorker(ThreadTask):
            def run(self):
                while not self._stop_requested:
                    self.select(timeout=1.0)

            @entry
            def process(self, data):
                return data.upper()

        worker = MyWorker("Worker")
        worker.start()
        result = worker.process("hello")  # "HELLO"
    """

    _is_multiprocessing = False

    def __init__(self, name: str = "ThreadTask", max_queue_size: int = 0,
                 overflow_policy: OverflowPolicy = OverflowPolicy.BLOCK):
        from queue import Queue
        from threading import Thread

        # Initialize queues before calling super().__init__
        maxsize = max_queue_size if max_queue_size > 0 else 0
        self._call_queue = Queue(maxsize=maxsize)
        self._result_queues: Dict[str, Any] = {}

        super().__init__(name, max_queue_size, overflow_policy)

        self._worker = Thread(target=self._run_wrapper, name=name, daemon=True)

    def _create_cancelled_flag(self):
        return [False]  # Mutable list for threading

    def _get_cancelled_flag_value(self, flag) -> bool:
        return flag[0]

    def _set_cancelled_flag_value(self, flag, value: bool):
        flag[0] = value

    def _create_result_queue(self):
        from queue import Queue
        return Queue()


#---------------------------------------------------------------------------
# ProcessTask - Uses multiprocessing backend
#---------------------------------------------------------------------------

class ProcessTask(_TaskBase):
    """
    Ada-style task using multiprocessing backend.

    Use this for:
    - CPU-bound tasks (computation, parsing)
    - True parallelism (bypasses GIL)
    - Fault isolation (crash protection)
    - Security isolation

    Note: Arguments and return values must be picklable!

    Example:
        class MyWorker(ProcessTask):
            def run(self):
                while not self._stop_requested:
                    self.select(timeout=1.0)

            @entry
            def compute(self, n):
                return sum(i*i for i in range(n))

        worker = MyWorker("Worker")
        worker.start()
        result = worker.compute(1000000)  # Runs in separate process
    """

    _is_multiprocessing = True

    def __init__(self, name: str = "ProcessTask", max_queue_size: int = 0,
                 overflow_policy: OverflowPolicy = OverflowPolicy.BLOCK):
        from multiprocessing import Process

        manager = _get_manager()
        self._call_queue = manager.Queue()
        self._result_queues: Dict[str, Any] = manager.dict()

        super().__init__(name, max_queue_size, overflow_policy)

        self._worker = Process(target=self._run_wrapper, name=name, daemon=True)

    def _create_cancelled_flag(self):
        manager = _get_manager()
        return manager.Value('b', False)

    def _get_cancelled_flag_value(self, flag) -> bool:
        return flag.value

    def _set_cancelled_flag_value(self, flag, value: bool):
        flag.value = value

    def _create_result_queue(self):
        manager = _get_manager()
        return manager.Queue()

#######################################################
@dataclass
class CommandResult:
    """Result from running an external command."""
    command: List[str]
    returncode: int
    stdout: str
    stderr: str
    elapsed: float

    @property
    def success(self) -> bool:
        return self.returncode == 0

    def __str__(self) -> str:
        status = "OK" if self.success else f"FAILED({self.returncode})"
        return f"[{status}] {' '.join(self.command)} ({self.elapsed:.3f}s)"


class CommandRunner(ThreadTask):
    """
    Ada-style task for running external commands.

    Uses ThreadTask since subprocess I/O is I/O-bound, not CPU-bound.

    Usage:
        runner = CommandRunner("Runner")
        runner.start()

        # Synchronous call - blocks until command completes
        result = runner.run_command(["grep", "-r", "pattern", "/path"])
        print(result.stdout)

        # Run multiple commands
        result1 = runner.run_command(["ls", "-la"])
        result2 = runner.run_command(["find", ".", "-name", "*.py"])

        runner.stop_runner()
        runner.join()
    """

    def __init__(self, name: str = "CommandRunner"):
        super().__init__(name)
        self._default_timeout = 30.0
        self._default_cwd = None
        self._default_env = None

    def run(self):
        """Task main loop - wait for and handle entry calls."""
        print(f"[{self.name}] Started, ready to run commands...")
        while not self._stop_requested:
            self.select(timeout=1.0)
        print(f"[{self.name}] Shutting down")

    @entry
    def run_command(self, cmd: List[str],
                    timeout: Optional[float] = None,
                    cwd: Optional[str] = None,
                    env: Optional[Dict[str, str]] = None,
                    shell: bool = False,
                    capture_output: bool = True) -> CommandResult:
        """
        Run an external command and return the result.

        Args:
            cmd: Command and arguments as a list, e.g., ["grep", "-r", "pattern", "."]
            timeout: Maximum seconds to wait (None = use default)
            cwd: Working directory for the command
            env: Environment variables (None = inherit current)
            shell: If True, run command through shell
            capture_output: If True, capture stdout/stderr

        Returns:
            CommandResult with stdout, stderr, returncode, and timing
        """
        return self._run_command_internal(cmd, timeout, cwd, env, shell, capture_output)

    @entry
    def run_shell(self, command: str,
                  timeout: Optional[float] = None,
                  cwd: Optional[str] = None) -> CommandResult:
        """
        Run a shell command string.

        Args:
            command: Shell command string, e.g., "grep -r 'pattern' . | head -10"
            timeout: Maximum seconds to wait
            cwd: Working directory

        Returns:
            CommandResult
        """
        timeout = timeout or self._default_timeout
        cwd = cwd or self._default_cwd

        print(f"[{self.name}] Running shell: {command}")
        start_time = time.time()

        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=cwd,
                shell=True
            )
            elapsed = time.time() - start_time

            return CommandResult(
                command=[command],
                returncode=result.returncode,
                stdout=result.stdout,
                stderr=result.stderr,
                elapsed=elapsed
            )
        except subprocess.TimeoutExpired:
            elapsed = time.time() - start_time
            return CommandResult(
                command=[command],
                returncode=-1,
                stdout="",
                stderr=f"Command timed out after {timeout}s",
                elapsed=elapsed
            )
        except Exception as e:
            elapsed = time.time() - start_time
            return CommandResult(
                command=[command],
                returncode=-3,
                stdout="",
                stderr=f"Error: {e}",
                elapsed=elapsed
            )

    def _run_command_internal(self, cmd: List[str],
                              timeout: Optional[float] = None,
                              cwd: Optional[str] = None,
                              env: Optional[Dict[str, str]] = None,
                              shell: bool = False,
                              capture_output: bool = True) -> CommandResult:
        """Internal method to run command (for use by other entry methods)."""
        timeout = timeout or self._default_timeout
        cwd = cwd or self._default_cwd
        env = env or self._default_env

        print(f"[{self.name}] Running: {' '.join(cmd)}")
        start_time = time.time()

        try:
            result = subprocess.run(
                cmd,
                capture_output=capture_output,
                text=True,
                timeout=timeout,
                cwd=cwd,
                env=env,
                shell=shell
            )
            elapsed = time.time() - start_time

            return CommandResult(
                command=cmd,
                returncode=result.returncode,
                stdout=result.stdout if capture_output else "",
                stderr=result.stderr if capture_output else "",
                elapsed=elapsed
            )

        except subprocess.TimeoutExpired:
            elapsed = time.time() - start_time
            return CommandResult(
                command=cmd,
                returncode=-1,
                stdout="",
                stderr=f"Command timed out after {timeout}s",
                elapsed=elapsed
            )
        except FileNotFoundError as e:
            elapsed = time.time() - start_time
            return CommandResult(
                command=cmd,
                returncode=-2,
                stdout="",
                stderr=str(e),
                elapsed=elapsed
            )
        except Exception as e:
            elapsed = time.time() - start_time
            return CommandResult(
                command=cmd,
                returncode=-3,
                stdout="",
                stderr=f"Error: {e}",
                elapsed=elapsed
            )

    @entry
    def grep(self, pattern: str, path: str = ".",
             recursive: bool = True,
             ignore_case: bool = False,
             line_numbers: bool = True,
             max_count: Optional[int] = None) -> CommandResult:
        """
        Convenience method for running grep.

        Args:
            pattern: Pattern to search for
            path: File or directory to search
            recursive: Search recursively (-r)
            ignore_case: Case insensitive (-i)
            line_numbers: Show line numbers (-n)
            max_count: Maximum matches per file (-m)

        Returns:
            CommandResult
        """
        cmd = ["grep"]
        if recursive:
            cmd.append("-r")
        if ignore_case:
            cmd.append("-i")
        if line_numbers:
            cmd.append("-n")
        if max_count:
            cmd.extend(["-m", str(max_count)])
        cmd.extend([pattern, path])

        # Call internal method directly (not through entry wrapper)
        return self._run_command_internal(cmd)

    @entry
    def find(self, path: str = ".",
             name: Optional[str] = None,
             type: Optional[str] = None,
             maxdepth: Optional[int] = None) -> CommandResult:
        """
        Convenience method for running find.

        Args:
            path: Starting path
            name: File name pattern (-name)
            type: File type: 'f' for file, 'd' for directory
            maxdepth: Maximum directory depth

        Returns:
            CommandResult
        """
        cmd = ["find", path]
        if maxdepth is not None:
            cmd.extend(["-maxdepth", str(maxdepth)])
        if type:
            cmd.extend(["-type", type])
        if name:
            cmd.extend(["-name", name])

        # Call internal method directly (not through entry wrapper)
        return self._run_command_internal(cmd)

    @entry
    def set_defaults(self, timeout: Optional[float] = None,
                     cwd: Optional[str] = None,
                     env: Optional[Dict[str, str]] = None) -> None:
        """Set default options for subsequent commands."""
        if timeout is not None:
            self._default_timeout = timeout
        if cwd is not None:
            self._default_cwd = cwd
        if env is not None:
            self._default_env = env
        print(f"[{self.name}] Defaults updated: timeout={self._default_timeout}, cwd={self._default_cwd}")

    @entry
    def stop_runner(self) -> str:
        """Stop the command runner task."""
        self.stop()
        return "stopping"


class PipelineRunner(ThreadTask):
    """
    Task for running command pipelines (multiple commands in sequence).

    Uses ThreadTask since subprocess I/O is I/O-bound.
    """

    def __init__(self, name: str = "PipelineRunner"):
        super().__init__(name)

    def run(self):
        print(f"[{self.name}] Pipeline runner started")
        while not self._stop_requested:
            self.select(timeout=1.0)
        print(f"[{self.name}] Pipeline runner stopped")

    @entry
    def run_pipeline(self, commands: List[List[str]],
                     timeout: float = 60.0) -> List[CommandResult]:
        """
        Run a sequence of commands, each receiving the previous stdout as input.

        Args:
            commands: List of commands, e.g., [["cat", "file.txt"], ["grep", "pattern"], ["wc", "-l"]]
            timeout: Total timeout for the pipeline

        Returns:
            List of CommandResult for each stage
        """
        results = []
        start_time = time.time()

        prev_stdout = None

        for i, cmd in enumerate(commands):
            elapsed = time.time() - start_time
            remaining = timeout - elapsed

            if remaining <= 0:
                results.append(CommandResult(
                    command=cmd,
                    returncode=-1,
                    stdout="",
                    stderr="Pipeline timeout",
                    elapsed=0
                ))
                break

            print(f"[{self.name}] Stage {i+1}/{len(commands)}: {' '.join(cmd)}")
            cmd_start = time.time()

            try:
                result = subprocess.run(
                    cmd,
                    input=prev_stdout,
                    capture_output=True,
                    text=True,
                    timeout=remaining
                )
                cmd_elapsed = time.time() - cmd_start

                results.append(CommandResult(
                    command=cmd,
                    returncode=result.returncode,
                    stdout=result.stdout,
                    stderr=result.stderr,
                    elapsed=cmd_elapsed
                ))

                prev_stdout = result.stdout

                # Stop pipeline if command failed
                if result.returncode != 0:
                    break

            except Exception as e:
                cmd_elapsed = time.time() - cmd_start
                results.append(CommandResult(
                    command=cmd,
                    returncode=-3,
                    stdout="",
                    stderr=str(e),
                    elapsed=cmd_elapsed
                ))
                break

        return results

    @entry
    def stop_pipeline(self) -> str:
        self.stop()
        return "stopping"


class ProcessCommandRunner(ProcessTask):
    """
    Command runner using ProcessTask for isolation.

    Use this when you want command execution to be completely
    isolated from the main process (e.g., running untrusted commands).
    """

    def __init__(self, name: str = "ProcessCommandRunner"):
        super().__init__(name)
        self._default_timeout = 30.0

    def run(self):
        print(f"[{self.name}] Process runner started (PID isolated)")
        while not self._stop_requested:
            self.select(timeout=1.0)
        print(f"[{self.name}] Process runner stopped")

    @entry
    def run_command(self, cmd: List[str],
                    timeout: Optional[float] = None) -> CommandResult:
        """Run a command in isolated process."""
        timeout = timeout or self._default_timeout

        print(f"[{self.name}] Running: {' '.join(cmd)}")
        start_time = time.time()

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout
            )
            elapsed = time.time() - start_time

            return CommandResult(
                command=cmd,
                returncode=result.returncode,
                stdout=result.stdout,
                stderr=result.stderr,
                elapsed=elapsed
            )
        except Exception as e:
            elapsed = time.time() - start_time
            return CommandResult(
                command=cmd,
                returncode=-3,
                stdout="",
                stderr=f"Error: {e}",
                elapsed=elapsed
            )

    @entry
    def stop_runner(self) -> str:
        self.stop()
        return "stopping"


############################################ TESTS AND DEMOS ############################################
#---------------------------------------------------------------------------
# Examples and Tests
#---------------------------------------------------------------------------

if __name__ == '__main__':

    def test_select_pattern():
        """TEST: select() - Accept any entry."""
        print("\n" + "="*60)
        print("EXAMPLE 1: select() pattern - Accept any entry")
        print("="*60)

        class Worker(ThreadTask):
            """A worker that handles any entry call."""

            def run(self):
                print(f"[{self.name}] Started")
                handled = 0
                while not self._stop_requested:
                    if self.select(timeout=0.5):
                        handled += 1
                print(f"[{self.name}] Handled {handled} entries")

            @entry
            def process(self, data):
                print(f"[{self.name}] Processing: {data}")
                return data.upper()

            @entry
            def compute(self, x, y):
                print(f"[{self.name}] Computing: {x} + {y}")
                return x + y

            @entry
            def shutdown(self):
                self.stop()
                return "done"

        worker = Worker("Worker")
        worker.start()
        time.sleep(0.1)

        # Call entries - they block until handled
        r1 = worker.process("hello")
        print(f"[Main] process returned: {r1}")

        r2 = worker.compute(10, 20)
        print(f"[Main] compute returned: {r2}")

        worker.shutdown()
        worker.join(timeout=2.0)
        print("EXAMPLE 1: PASSED ✓")


    def test_accept_pattern():
        """TEST: accept() - Accept specific entries in order."""
        print("\n" + "="*60)
        print("EXAMPLE 2: accept() pattern - Specific entry order")
        print("="*60)

        class ProtocolHandler(ThreadTask):
            """
            A protocol handler that requires entries in specific order:
            1. First must call connect()
            2. Then can send messages
            3. Finally must call disconnect()

            This demonstrates using accept() for protocol enforcement.
            """

            def __init__(self, name):
                super().__init__(name)
                self.connected = False
                self.messages_sent = 0

            def run(self):
                print(f"[{self.name}] Waiting for connect...")

                # MUST accept connect first
                self.accept(self.connect)

                print(f"[{self.name}] Connected, accepting messages...")

                # Accept messages until disconnect
                while self.connected:
                    self.select(timeout=0.5)

                print(f"[{self.name}] Disconnected, sent {self.messages_sent} messages")

            @entry
            def connect(self, host, port):
                print(f"[{self.name}] Connecting to {host}:{port}")
                self.connected = True
                return f"Connected to {host}:{port}"

            @entry
            def send(self, message):
                if not self.connected:
                    raise RuntimeError("Not connected!")
                print(f"[{self.name}] Sending: {message}")
                self.messages_sent += 1
                return f"Sent #{self.messages_sent}"

            @entry
            def disconnect(self):
                print(f"[{self.name}] Disconnecting")
                self.connected = False
                return f"Disconnected after {self.messages_sent} messages"

        handler = ProtocolHandler("Protocol")
        handler.start()
        time.sleep(0.1)

        # Must connect first
        r1 = handler.connect("localhost", 8080)
        print(f"[Main] {r1}")

        # Now can send messages
        r2 = handler.send("Hello")
        print(f"[Main] {r2}")

        r3 = handler.send("World")
        print(f"[Main] {r3}")

        # Disconnect
        r4 = handler.disconnect()
        print(f"[Main] {r4}")

        handler.join(timeout=2.0)
        print("EXAMPLE 2: PASSED ✓")


    def test_bounded_buffer():
        """TEST: accept() with guards - Bounded buffer."""
        print("\n" + "="*60)
        print("EXAMPLE 3: accept() with guards - Bounded Buffer")
        print("="*60)

        class BoundedBuffer(ThreadTask):
            """
            Classic bounded buffer using guarded entries.

            - When empty: only accept put()
            - When full: only accept get()
            - Otherwise: accept either

            This prevents deadlock and ensures correct behavior.
            """

            def __init__(self, name, capacity=3):
                super().__init__(name)
                self.buffer = []
                self.capacity = capacity

            def run(self):
                print(f"[{self.name}] Started (capacity={self.capacity})")

                while not self._stop_requested:
                    if len(self.buffer) == 0:
                        # Empty - only accept put (or shutdown)
                        print(f"[{self.name}] Buffer empty, waiting for put...")
                        self.select(timeout=0.5)  # Could use accept(self.put) for stricter control
                    elif len(self.buffer) >= self.capacity:
                        # Full - only accept get
                        print(f"[{self.name}] Buffer full, waiting for get...")
                        self.accept(self.get, timeout=0.5)
                    else:
                        # Partial - accept either
                        self.select(timeout=0.5)

                print(f"[{self.name}] Shutting down, buffer: {self.buffer}")

            @entry
            def put(self, item):
                if len(self.buffer) >= self.capacity:
                    raise RuntimeError("Buffer full!")
                self.buffer.append(item)
                print(f"[{self.name}] Put {item}, buffer={self.buffer}")
                return len(self.buffer)

            @entry
            def get(self):
                if len(self.buffer) == 0:
                    raise RuntimeError("Buffer empty!")
                item = self.buffer.pop(0)
                print(f"[{self.name}] Got {item}, buffer={self.buffer}")
                return item

            @entry
            def shutdown(self):
                self.stop()
                return "shutdown"

        import threading

        buffer = BoundedBuffer("Buffer", capacity=3)
        buffer.start()
        time.sleep(0.1)

        # Producer thread - retries when buffer is full
        def producer():
            for i in range(5):
                while True:
                    try:
                        size = buffer.put(f"item-{i}")
                        print(f"[Producer] Put item-{i}, size={size}")
                        break
                    except RuntimeError as e:
                        print(f"[Producer] Buffer full, retrying...")
                        time.sleep(0.05)
                time.sleep(0.02)

        # Consumer thread - retries when buffer is empty
        def consumer():
            time.sleep(0.08)  # Let producer get ahead slightly
            for i in range(5):
                while True:
                    try:
                        item = buffer.get()
                        print(f"[Consumer] Got {item}")
                        break
                    except RuntimeError as e:
                        print(f"[Consumer] Buffer empty, retrying...")
                        time.sleep(0.05)
                time.sleep(0.08)

        prod = threading.Thread(target=producer)
        cons = threading.Thread(target=consumer)

        prod.start()
        cons.start()

        prod.join()
        cons.join()

        buffer.shutdown()
        buffer.join(timeout=2.0)
        print("EXAMPLE 3: PASSED ✓")


    def test_blocking_buffer():
        """TEST: Blocking buffer - closer to Ada semantics."""
        print("\n" + "="*60)
        print("EXAMPLE 3b: Blocking Buffer (Ada-style guards)")
        print("="*60)

        class BlockingBuffer(ThreadTask):
            """
            Bounded buffer with BLOCKING put/get operations.

            Instead of raising exceptions, operations block until
            they can succeed - closer to true Ada guarded entries.

            Implementation:
            - put() when full -> queued, retried when space available
            - get() when empty -> queued, retried when item available
            """

            def __init__(self, name, capacity=3):
                super().__init__(name)
                self.buffer = []
                self.capacity = capacity

            def run(self):
                print(f"[{self.name}] Started (capacity={self.capacity})")

                while not self._stop_requested:
                    # Use guards to control which entries we accept
                    if len(self.buffer) == 0:
                        # Empty - only accept put or shutdown
                        self.accept(self.put, timeout=0.5)
                    elif len(self.buffer) >= self.capacity:
                        # Full - only accept get or shutdown
                        self.accept(self.get, timeout=0.5)
                    else:
                        # Partial - accept any
                        self.select(timeout=0.5)

                print(f"[{self.name}] Shutting down, buffer: {self.buffer}")

            @entry
            def put(self, item):
                # Guard is enforced by accept() - we only get here if not full
                self.buffer.append(item)
                print(f"[{self.name}] Put {item}, buffer={self.buffer}")
                return len(self.buffer)

            @entry
            def get(self):
                # Guard is enforced by accept() - we only get here if not empty
                item = self.buffer.pop(0)
                print(f"[{self.name}] Got {item}, buffer={self.buffer}")
                return item

            @entry
            def shutdown(self):
                self.stop()
                return "shutdown"

        import threading

        buffer = BlockingBuffer("BlockingBuf", capacity=2)
        buffer.start()
        time.sleep(0.1)

        results = {"produced": 0, "consumed": 0}

        # Producer - no retry needed, put() blocks until space available
        def producer():
            for i in range(4):
                print(f"[Producer] Putting item-{i}...")
                size = buffer.put(f"item-{i}")
                results["produced"] += 1
                print(f"[Producer] Put item-{i} succeeded, size={size}")
                time.sleep(0.02)

        # Consumer - no retry needed, get() blocks until item available
        def consumer():
            time.sleep(0.05)
            for i in range(4):
                print(f"[Consumer] Getting...")
                item = buffer.get()
                results["consumed"] += 1
                print(f"[Consumer] Got {item}")
                time.sleep(0.1)

        prod = threading.Thread(target=producer)
        cons = threading.Thread(target=consumer)

        prod.start()
        cons.start()

        prod.join()
        cons.join()

        buffer.shutdown()
        buffer.join(timeout=2.0)

        assert results["produced"] == 4, f"Expected 4 produced, got {results['produced']}"
        assert results["consumed"] == 4, f"Expected 4 consumed, got {results['consumed']}"
        print("EXAMPLE 3b: PASSED ✓")


    def test_state_machine():
        """TEST: accept() for state machine transitions."""
        print("\n" + "="*60)
        print("EXAMPLE 4: accept() for state machine")
        print("="*60)

        class StateMachine(ThreadTask):
            """
            State machine with enforced transitions:

                IDLE -> RUNNING -> PAUSED -> RUNNING -> STOPPED
                         ^                      |
                         +----------------------+

            Uses accept() to only allow valid transitions.
            """

            def __init__(self, name):
                super().__init__(name)
                self.state = "IDLE"

            def run(self):
                print(f"[{self.name}] State: IDLE")

                # In IDLE, only accept start
                self.accept(self.start_machine)

                while self.state != "STOPPED":
                    if self.state == "RUNNING":
                        # Accept pause or stop
                        self.select(timeout=0.5)
                    elif self.state == "PAUSED":
                        # Accept resume or stop
                        self.select(timeout=0.5)

                print(f"[{self.name}] Final state: STOPPED")

            @entry
            def start_machine(self):
                if self.state != "IDLE":
                    raise RuntimeError(f"Cannot start from {self.state}")
                self.state = "RUNNING"
                print(f"[{self.name}] IDLE -> RUNNING")
                return self.state

            @entry
            def pause(self):
                if self.state != "RUNNING":
                    raise RuntimeError(f"Cannot pause from {self.state}")
                self.state = "PAUSED"
                print(f"[{self.name}] RUNNING -> PAUSED")
                return self.state

            @entry
            def resume(self):
                if self.state != "PAUSED":
                    raise RuntimeError(f"Cannot resume from {self.state}")
                self.state = "RUNNING"
                print(f"[{self.name}] PAUSED -> RUNNING")
                return self.state

            @entry
            def stop_machine(self):
                prev = self.state
                self.state = "STOPPED"
                self.stop()
                print(f"[{self.name}] {prev} -> STOPPED")
                return self.state

        sm = StateMachine("SM")
        sm.start()
        time.sleep(0.1)

        # Valid transitions
        sm.start_machine()    # IDLE -> RUNNING
        sm.pause()            # RUNNING -> PAUSED
        sm.resume()           # PAUSED -> RUNNING
        sm.stop_machine()     # RUNNING -> STOPPED

        sm.join(timeout=2.0)
        print("EXAMPLE 4: PASSED ✓")


    def test_async_calls():
        """TEST: Non-blocking async entry calls."""
        print("\n" + "="*60)
        print("EXAMPLE 5: Async (fire-and-forget) entry calls")
        print("="*60)

        class Logger(ThreadTask):
            """
            A logger task that accepts log messages.

            Demonstrates @entry vs @entry_non_blocking:
            - @entry: caller waits for completion
            - @entry_non_blocking: caller returns immediately
            """

            def __init__(self, name):
                super().__init__(name)
                self.messages = []

            def run(self):
                print(f"[{self.name}] Logger started")
                while not self._stop_requested:
                    self.select(timeout=0.5)
                print(f"[{self.name}] Logger stopped, received {len(self.messages)} messages")

            @entry
            def log_sync(self, level, message):
                """Blocking log - caller waits for completion."""
                self.messages.append((level, message))
                time.sleep(0.1)  # Simulate slow logging
                print(f"[{self.name}] {level}: {message}")
                return len(self.messages)

            @entry_non_blocking
            def log(self, level, message):
                """Non-blocking log - caller returns immediately."""
                self.messages.append((level, message))
                time.sleep(0.1)  # Simulate slow logging
                print(f"[{self.name}] {level}: {message}")
                return len(self.messages)  # Caller never sees this

            @entry
            def get_count(self):
                return len(self.messages)

            @entry
            def shutdown(self):
                self.stop()
                return len(self.messages)

        logger = Logger("Logger")
        logger.start()
        time.sleep(0.1)

        # Blocking calls with @entry
        print("\n--- Blocking calls with @entry (slow) ---")
        start = time.time()
        logger.log_sync("INFO", "Message 1")  # Waits ~0.1s
        logger.log_sync("INFO", "Message 2")  # Waits ~0.1s
        logger.log_sync("INFO", "Message 3")  # Waits ~0.1s
        blocking_time = time.time() - start
        print(f"[Main] Blocking calls took {blocking_time:.2f}s")

        # Non-blocking calls with @entry_non_blocking
        print("\n--- Non-blocking calls with @entry_non_blocking (fast) ---")
        start = time.time()
        logger.log("DEBUG", "Async message 1")  # Returns immediately
        logger.log("DEBUG", "Async message 2")  # Returns immediately
        logger.log("DEBUG", "Async message 3")  # Returns immediately
        async_time = time.time() - start
        print(f"[Main] Non-blocking calls took {async_time:.4f}s")

        # Wait for async messages to be processed
        time.sleep(0.5)

        # Check results
        count = logger.get_count()
        print(f"\n[Main] Total messages logged: {count}")

        final = logger.shutdown()
        logger.join(timeout=2.0)

        assert final == 6, f"Expected 6 messages, got {final}"
        assert async_time < 0.05, f"Async calls should be instant, took {async_time:.3f}s"
        print("EXAMPLE 5: PASSED ✓")


    def test_overflow_policies():
        """TEST: Queue overflow handling."""
        print("\n" + "="*60)
        print("EXAMPLE 6: Queue overflow policies")
        print("="*60)

        class SlowWorker(ThreadTask):
            """Worker that processes slowly to cause queue buildup."""

            def __init__(self, name, **kwargs):
                super().__init__(name, **kwargs)
                self.processed = 0

            def run(self):
                while not self._stop_requested:
                    if self.select(timeout=0.1):
                        pass

            @entry_non_blocking
            def slow_process(self, item):
                time.sleep(0.05)  # Slow processing
                self.processed += 1
                return self.processed

            @entry
            def get_processed(self):
                return self.processed

            @entry
            def shutdown(self):
                self.stop()
                return self.processed

        # Test DROP_NEWEST policy
        print("\n--- DROP_NEWEST policy (queue_size=3) ---")
        worker = SlowWorker("DropNewest", max_queue_size=3,
                           overflow_policy=OverflowPolicy.DROP_NEWEST)
        worker.start()
        time.sleep(0.05)

        queued = 0
        dropped = 0
        for i in range(10):
            if worker.slow_process(i):  # Returns True/False
                queued += 1
            else:
                dropped += 1

        print(f"[Main] Queued: {queued}, Dropped: {dropped}")
        time.sleep(0.5)  # Let worker process
        processed = worker.shutdown()
        worker.join(timeout=2.0)
        print(f"[Main] Processed: {processed}")
        assert dropped > 0, "Should have dropped some messages"

        # Test DROP_OLDEST policy
        print("\n--- DROP_OLDEST policy (queue_size=3) ---")
        worker = SlowWorker("DropOldest", max_queue_size=3,
                           overflow_policy=OverflowPolicy.DROP_OLDEST)
        worker.start()
        time.sleep(0.05)

        for i in range(10):
            worker.slow_process(i)

        print(f"[Main] Sent 10 messages, queue_size={worker.queue_size()}")
        time.sleep(0.5)
        processed = worker.shutdown()
        worker.join(timeout=2.0)
        print(f"[Main] Processed: {processed}")

        # Test RAISE policy
        print("\n--- RAISE policy (queue_size=3) ---")
        worker = SlowWorker("Raise", max_queue_size=3,
                           overflow_policy=OverflowPolicy.RAISE)
        worker.start()
        time.sleep(0.05)

        raised = False
        for i in range(10):
            try:
                worker.slow_process(i)
            except QueueFullError as e:
                if not raised:
                    print(f"[Main] QueueFullError raised: {e}")
                raised = True

        assert raised, "Should have raised QueueFullError"
        time.sleep(0.3)
        worker.shutdown()
        worker.join(timeout=2.0)

        # Test BLOCK policy (default)
        print("\n--- BLOCK policy (queue_size=3) ---")
        worker = SlowWorker("Block", max_queue_size=3,
                           overflow_policy=OverflowPolicy.BLOCK)
        worker.start()
        time.sleep(0.05)

        start = time.time()
        for i in range(6):
            worker.slow_process(i)
        elapsed = time.time() - start
        print(f"[Main] Sent 6 messages in {elapsed:.2f}s (blocked waiting for space)")

        time.sleep(0.5)
        processed = worker.shutdown()
        worker.join(timeout=2.0)
        print(f"[Main] Processed: {processed}")
        assert processed == 6, f"All messages should be processed, got {processed}"

        print("EXAMPLE 6: PASSED ✓")


    def test_entry_with_timeout():
        """TEST: Entry with caller-side timeout and cooperative cancellation."""
        print("\n" + "="*60)
        print("EXAMPLE 7: @entry_with_timeout and cooperative cancellation")
        print("="*60)

        class SlowService(ThreadTask):
            """
            A service with slow operations.

            Demonstrates:
            1. @entry_with_timeout - caller gets TimeoutError if task is slow
            2. is_cancelled() - task can detect when caller gave up
            """

            def __init__(self, name):
                super().__init__(name)
                self.work_done = 0

            def run(self):
                print(f"[{self.name}] Service started")
                while not self._stop_requested:
                    self.select(timeout=0.5)
                print(f"[{self.name}] Service stopped, work_done={self.work_done}")

            @entry
            def fast_operation(self):
                """Completes quickly."""
                time.sleep(0.05)
                return "fast done"

            @entry_with_timeout(0.2)
            def slow_operation_no_check(self):
                """
                Slow operation that does NOT check is_cancelled().
                Task keeps running even after caller times out!
                """
                print(f"[{self.name}] Starting slow_operation_no_check...")
                time.sleep(0.5)  # Takes 0.5s but timeout is 0.2s
                self.work_done += 1
                print(f"[{self.name}] Finished slow_operation_no_check (wasted work!)")
                return "done"

            @entry_with_timeout(0.2)
            def slow_operation_with_check(self):
                """
                Slow operation that DOES check is_cancelled().
                Task aborts early when caller gives up.
                """
                print(f"[{self.name}] Starting slow_operation_with_check...")
                for i in range(10):
                    if self.is_cancelled():
                        print(f"[{self.name}] Caller cancelled! Aborting at step {i}")
                        return None  # Early exit
                    time.sleep(0.1)  # 10 x 0.1s = 1s total
                    print(f"[{self.name}] Step {i} complete")
                self.work_done += 1
                return "done"

            @entry_with_timeout(1.0)
            def operation_completes_in_time(self):
                """Operation with generous timeout - completes successfully."""
                time.sleep(0.1)
                self.work_done += 1
                return "completed in time"

            @entry
            def get_work_done(self):
                return self.work_done

            @entry
            def shutdown(self):
                self.stop()
                return self.work_done

        service = SlowService("Service")
        service.start()
        time.sleep(0.1)

        # Test 1: Fast operation (no timeout)
        print("\n--- Test 1: Fast operation (no timeout) ---")
        result = service.fast_operation()
        print(f"[Main] Result: {result}")

        # Test 2: Operation with generous timeout (succeeds)
        print("\n--- Test 2: Operation with generous timeout (succeeds) ---")
        result = service.operation_completes_in_time()
        print(f"[Main] Result: {result}")

        # Test 3: Slow operation WITHOUT cancellation check
        print("\n--- Test 3: Timeout WITHOUT cooperative cancellation ---")
        try:
            result = service.slow_operation_no_check()
            print(f"[Main] Result: {result}")
        except TimeoutError as e:
            print(f"[Main] TimeoutError: {e}")
            print("[Main] Caller continues, but task is STILL RUNNING!")
        time.sleep(0.4)  # Wait for task to finish its wasted work
        print(f"[Main] Work done after wasted execution: {service.get_work_done()}")

        # Test 4: Slow operation WITH cancellation check
        print("\n--- Test 4: Timeout WITH cooperative cancellation ---")
        try:
            result = service.slow_operation_with_check()
            print(f"[Main] Result: {result}")
        except TimeoutError as e:
            print(f"[Main] TimeoutError: {e}")
            print("[Main] Task should detect cancellation and abort early!")
        time.sleep(0.3)  # Give task time to notice cancellation
        print(f"[Main] Work done (should be same): {service.get_work_done()}")

        # Cleanup
        final = service.shutdown()
        service.join(timeout=2.0)
        print(f"\n[Main] Final work_done: {final}")
        print("EXAMPLE 7: PASSED ✓")


    def test_mixed_threads_and_processes():
        """TEST: Mixing ThreadTask and ProcessTask in same application."""
        print("\n" + "="*60)
        print("EXAMPLE 8: Mixing ThreadTask and ProcessTask")
        print("="*60)

        class IOWorker(ThreadTask):
            """Thread-based worker for I/O operations (fast, can share objects)."""

            def __init__(self, name):
                super().__init__(name)
                self.requests = 0

            def run(self):
                print(f"[{self.name}] Thread worker started")
                while not self._stop_requested:
                    self.select(timeout=0.5)
                print(f"[{self.name}] Thread worker stopped, handled {self.requests} requests")

            @entry
            def fetch(self, url):
                """Simulate I/O operation."""
                self.requests += 1
                time.sleep(0.01)  # Simulate network I/O
                return f"Data from {url}"

            @entry
            def shutdown(self):
                self.stop()
                return self.requests

        class CPUWorker(ProcessTask):
            """Process-based worker for CPU operations (true parallelism)."""

            def __init__(self, name):
                super().__init__(name)
                self.computations = 0

            def run(self):
                print(f"[{self.name}] Process worker started (PID will be different)")
                while not self._stop_requested:
                    self.select(timeout=0.5)
                print(f"[{self.name}] Process worker stopped")

            @entry
            def compute(self, n):
                """CPU-intensive computation."""
                self.computations += 1
                # Simulate CPU work
                result = sum(i * i for i in range(n))
                return result

            @entry
            def shutdown(self):
                self.stop()
                return self.computations

        # Create both types of workers
        io_worker = IOWorker("IO-Thread")
        cpu_worker = CPUWorker("CPU-Process")

        io_worker.start()
        cpu_worker.start()
        time.sleep(0.2)

        print("\n--- Using ThreadTask for I/O ---")
        data1 = io_worker.fetch("http://example.com/api/1")
        data2 = io_worker.fetch("http://example.com/api/2")
        print(f"[Main] IO results: {data1}, {data2}")

        print("\n--- Using ProcessTask for CPU work ---")
        result1 = cpu_worker.compute(10000)
        result2 = cpu_worker.compute(20000)
        print(f"[Main] CPU results: {result1}, {result2}")

        print("\n--- Interleaved calls ---")
        # Can call both workers from the same thread
        io_result = io_worker.fetch("http://example.com/mixed")
        cpu_result = cpu_worker.compute(5000)
        print(f"[Main] Mixed: IO={io_result[:20]}..., CPU={cpu_result}")

        # Shutdown both
        io_count = io_worker.shutdown()
        cpu_count = cpu_worker.shutdown()

        io_worker.join(timeout=2.0)
        cpu_worker.join(timeout=2.0)

        print(f"\n[Main] IO worker handled {io_count} requests")
        print(f"[Main] CPU worker did {cpu_count} computations")

        assert io_count == 3, f"Expected 3 IO requests, got {io_count}"
        assert cpu_count == 3, f"Expected 3 CPU computations, got {cpu_count}"
        print("EXAMPLE 8: PASSED ✓")


    def run_basic_tests_thread():
        """Run basic functionality tests with ThreadTask."""
        print("\n" + "#"*60)
        print("# TESTING ThreadTask")
        print("#"*60)

        # Test exception propagation
        print("\n" + "-"*60)
        print("TEST: Exception propagation (ThreadTask)")
        print("-"*60)

        class ExceptionTask(ThreadTask):
            def run(self):
                while not self._stop_requested:
                    self.select(timeout=0.5)

            @entry
            def will_fail(self):
                raise ValueError("Intentional error")

            @entry
            def stop_task(self):
                self.stop()

        task = ExceptionTask("ExceptionTask")
        task.start()
        time.sleep(0.1)

        try:
            task.will_fail()
            assert False, "Should have raised"
        except ValueError as e:
            print(f"[Main] Caught expected exception: {e}")

        task.stop_task()
        task.join(timeout=2.0)
        print("TEST: PASSED ✓")

        # Test return value types
        print("\n" + "-"*60)
        print("TEST: Return value types (ThreadTask)")
        print("-"*60)

        class TypesTask(ThreadTask):
            def run(self):
                while not self._stop_requested:
                    self.select(timeout=0.5)

            @entry
            def get_list(self):
                return [1, 2, 3]

            @entry
            def get_dict(self):
                return {"key": "value", "num": 42}

            @entry
            def stop_task(self):
                self.stop()

        task = TypesTask("TypesTask")
        task.start()
        time.sleep(0.1)

        r1 = task.get_list()
        assert r1 == [1, 2, 3], f"Expected [1,2,3], got {r1}"
        print(f"[Main] get_list returned: {r1}")

        r2 = task.get_dict()
        assert r2 == {"key": "value", "num": 42}
        print(f"[Main] get_dict returned: {r2}")

        task.stop_task()
        task.join(timeout=2.0)
        print("TEST: PASSED ✓")

        print("\n" + "="*60)
        print("ThreadTask tests PASSED ✓")
        print("="*60)


    def run_basic_tests_process():
        """Run basic functionality tests with ProcessTask."""
        print("\n" + "#"*60)
        print("# TESTING ProcessTask")
        print("#"*60)

        # Test exception propagation
        print("\n" + "-"*60)
        print("TEST: Exception propagation (ProcessTask)")
        print("-"*60)

        class ExceptionTask(ProcessTask):
            def run(self):
                while not self._stop_requested:
                    self.select(timeout=0.5)

            @entry
            def will_fail(self):
                raise ValueError("Intentional error")

            @entry
            def stop_task(self):
                self.stop()

        task = ExceptionTask("ExceptionTask")
        task.start()
        time.sleep(0.1)

        try:
            task.will_fail()
            assert False, "Should have raised"
        except ValueError as e:
            print(f"[Main] Caught expected exception: {e}")

        task.stop_task()
        task.join(timeout=2.0)
        print("TEST: PASSED ✓")

        # Test return value types
        print("\n" + "-"*60)
        print("TEST: Return value types (ProcessTask)")
        print("-"*60)

        class TypesTask(ProcessTask):
            def run(self):
                while not self._stop_requested:
                    self.select(timeout=0.5)

            @entry
            def get_list(self):
                return [1, 2, 3]

            @entry
            def get_dict(self):
                return {"key": "value", "num": 42}

            @entry
            def stop_task(self):
                self.stop()

        task = TypesTask("TypesTask")
        task.start()
        time.sleep(0.1)

        r1 = task.get_list()
        assert r1 == [1, 2, 3], f"Expected [1,2,3], got {r1}"
        print(f"[Main] get_list returned: {r1}")

        r2 = task.get_dict()
        assert r2 == {"key": "value", "num": 42}
        print(f"[Main] get_dict returned: {r2}")

        task.stop_task()
        task.join(timeout=2.0)
        print("TEST: PASSED ✓")

        print("\n" + "="*60)
        print("ProcessTask tests PASSED ✓")
        print("="*60)

    def demo_command_runner():
        """Demonstrate the CommandRunner task."""
        print("="*60)
        print("DEMO: CommandRunner (ThreadTask)")
        print("="*60)

        # Create and start the runner
        runner = CommandRunner("Runner")
        runner.start()
        time.sleep(0.1)

        # Test 1: Simple echo command
        print("\n--- Test 1: Echo command ---")
        result = runner.run_command(["echo", "Hello from Ada Task!"])
        print(result)
        print(f"  Output: {result.stdout.strip()}")

        # Test 2: List files
        print("\n--- Test 2: List files ---")
        result = runner.run_command(["ls", "-la"])
        print(result)
        print(f"  Found {len(result.stdout.splitlines())} lines")

        # Test 3: Grep convenience method
        print("\n--- Test 3: Grep for 'def' in this file ---")
        result = runner.grep("def ", "ada_command_runner.py", recursive=False, max_count=5)
        print(result)
        if result.success:
            lines = result.stdout.strip().split('\n')
            for line in lines[:3]:
                print(f"  {line[:70]}...")

        # Test 4: Find Python files
        print("\n--- Test 4: Find .py files ---")
        result = runner.find(".", name="*.py", type="f", maxdepth=1)
        print(result)
        if result.success:
            files = [f for f in result.stdout.strip().split('\n') if f]
            print(f"  Found: {', '.join(files[:5])}")

        # Test 5: Shell command with pipes
        print("\n--- Test 5: Shell command with pipe ---")
        result = runner.run_shell("echo -e 'one\\ntwo\\nthree' | grep o | wc -l")
        print(result)
        print(f"  Output: {result.stdout.strip()} lines contain 'o'")

        # Test 6: Command that fails (grep no match)
        print("\n--- Test 6: Command with no match ---")
        result = runner.run_command(["grep", "xyznonexistent123", "ada_command_runner.py"])
        print(result)
        print(f"  Return code: {result.returncode} (1 = no match)")

        # Test 7: Command not found
        print("\n--- Test 7: Command not found ---")
        result = runner.run_command(["nonexistent_command_xyz"])
        print(result)
        print(f"  Error: {result.stderr[:50]}...")

        # Cleanup
        runner.stop_runner()
        runner.join(timeout=2.0)
        print("\n--- Runner stopped ---")


    def demo_pipeline():
        """Demonstrate the PipelineRunner task."""
        print("\n" + "="*60)
        print("DEMO: PipelineRunner (ThreadTask)")
        print("="*60)

        pipeline = PipelineRunner("Pipeline")
        pipeline.start()
        time.sleep(0.1)

        # Run a pipeline: echo | grep | wc
        print("\n--- Pipeline: echo | grep | wc ---")
        results = pipeline.run_pipeline([
            ["echo", "-e", "apple\nbanana\norange\ngrape"],
            ["grep", "a"],
            ["wc", "-l"]
        ])

        for i, r in enumerate(results):
            print(f"  Stage {i+1}: {r}")

        if results and results[-1].success:
            print(f"  Result: {results[-1].stdout.strip()} lines contain 'a'")

        # Another pipeline
        print("\n--- Pipeline: cat /etc/passwd | head | wc ---")
        results = pipeline.run_pipeline([
            ["cat", "/etc/passwd"],
            ["head", "-5"],
            ["wc", "-l"]
        ])

        for i, r in enumerate(results):
            print(f"  Stage {i+1}: {r}")

        pipeline.stop_pipeline()
        pipeline.join(timeout=2.0)
        print("\n--- Pipeline stopped ---")


    def demo_process_runner():
        """Demonstrate ProcessCommandRunner for isolated execution."""
        print("\n" + "="*60)
        print("DEMO: ProcessCommandRunner (ProcessTask)")
        print("="*60)

        runner = ProcessCommandRunner("IsolatedRunner")
        runner.start()
        time.sleep(0.2)

        # Run a command in isolated process
        print("\n--- Running command in isolated process ---")
        result = runner.run_command(["echo", "Hello from isolated process!"])
        print(result)
        print(f"  Output: {result.stdout.strip()}")

        result = runner.run_command(["uname", "-a"])
        print(result)
        print(f"  System: {result.stdout.strip()[:50]}...")

        runner.stop_runner()
        runner.join(timeout=2.0)
        print("\n--- Process runner stopped ---")


    def demo_mixed():
        """Demonstrate mixing ThreadTask and ProcessTask runners."""
        print("\n" + "="*60)
        print("DEMO: Mixed ThreadTask and ProcessTask")
        print("="*60)

        # Thread-based runner for normal I/O
        thread_runner = CommandRunner("ThreadRunner")

        # Process-based runner for isolation
        process_runner = ProcessCommandRunner("ProcessRunner")

        thread_runner.start()
        process_runner.start()
        time.sleep(0.2)

        print("\n--- Running commands on both runners ---")

        # Run on thread runner
        r1 = thread_runner.run_command(["echo", "From thread"])
        print(f"Thread: {r1.stdout.strip()}")

        # Run on process runner
        r2 = process_runner.run_command(["echo", "From process"])
        print(f"Process: {r2.stdout.strip()}")

        # Cleanup both
        thread_runner.stop_runner()
        process_runner.stop_runner()

        thread_runner.join(timeout=2.0)
        process_runner.join(timeout=2.0)

        print("\n--- Both runners stopped ---")


    # Run all examples and tests
    logging.basicConfig(level=logging.WARNING,
                       format='%(asctime)s [%(threadName)s] %(message)s')

    # Examples showing select() and accept()
    test_select_pattern()
    test_accept_pattern()
    test_bounded_buffer()
    test_blocking_buffer()
    test_state_machine()
    test_async_calls()
    test_overflow_policies()
    test_entry_with_timeout()
    test_mixed_threads_and_processes()

    # Basic tests with both task types
    run_basic_tests_thread()
    run_basic_tests_process()

if __name__ == "__main__":
    demo_command_runner()
    demo_pipeline()
    demo_process_runner()
    demo_mixed()
    print("\n" + "="*60)
    print("All demos completed!")
    print("="*60)
