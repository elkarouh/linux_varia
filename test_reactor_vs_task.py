#!/usr/bin/env python3
"""
Comparison: h_reactor.py vs h_ada_task.py
=======================================

This file demonstrates and compares two different concurrency models:

1. h_reactor.py - Event-driven Reactor Pattern
2. h_ada_task.py  - Ada-style Tasking with Rendezvous

Both are useful but serve different purposes. This file includes:
- Architectural explanations with ASCII diagrams
- Side-by-side code comparisons
- Working examples of each pattern
- Examples of combining both models


ARCHITECTURAL COMPARISON
========================

h_reactor.py - Single Reactor, Multiple Objects
───────────────────────────────────────────────

        ┌─────────────────────────────────────┐
        │         Reactor (1 thread)          │
        │  ┌───────┐ ┌───────┐ ┌───────────┐ │
        │  │Timers │ │Select │ │ Commands  │ │
        │  └───────┘ └───────┘ └───────────┘ │
        └────────────────┬────────────────────┘
                         │ runs callbacks
        ┌────────────────┼────────────────┐
        ▼                ▼                ▼
   ┌─────────┐     ┌─────────┐     ┌─────────┐
   │ Task A  │     │ Task B  │     │ Task C  │
   │(object) │     │(object) │     │(object) │
   └─────────┘     └─────────┘     └─────────┘

   ALL code runs in ONE thread (the reactor thread).
   Objects register callbacks; reactor calls them when events occur.
   Communication via pub/sub channels or direct method calls.


h_ada_task.py - Multiple Independent Tasks
────────────────────────────────────────

   ┌─────────────────┐    ┌─────────────────┐
   │   Task A        │    │   Task B        │
   │   (thread)      │    │   (thread)      │
   │                 │    │                 │
   │  while True:    │    │  while True:    │
   │    select()     │    │    select()     │
   │    # handle     │    │    # handle     │
   └────────┬────────┘    └────────┬────────┘
            │                      │
            │ @entry call          │ @entry call
            │ (rendezvous)         │ (rendezvous)
            ▼                      ▼
   ┌─────────────────────────────────────────┐
   │              Main Thread                 │
   │   result = taskA.do_work(data)          │
   │   result = taskB.process(item)          │
   └─────────────────────────────────────────┘

   Each task is its OWN thread (or process).
   Caller BLOCKS waiting for the task to accept and complete.
   Direct return values and exception propagation.


KEY DIFFERENCES
===============

┌─────────────────────┬────────────────────────────┬────────────────────────────┐
│ Aspect              │ h_reactor.py               │ h_ada_task.py                │
├─────────────────────┼────────────────────────────┼────────────────────────────┤
│ Paradigm            │ Event-driven Reactor       │ Ada-style Rendezvous       │
│ Execution Model     │ Single-threaded loop       │ Multi-threaded/process     │
│ Communication       │ Pub/Sub + Callbacks        │ Synchronized Entry Calls   │
│ Caller waits?       │ No (fire-and-forget)       │ Yes (blocks until done)    │
│ Return values       │ Via callbacks/pub-sub      │ Direct return from @entry  │
│ Exception handling  │ Logged in reactor          │ Propagated to caller       │
│ State isolation     │ Shared (same thread)       │ Isolated (per task)        │
│ I/O handling        │ Built-in select()          │ Must wrap in entry         │
│ Subprocess support  │ Built-in ProcessReader     │ Wrap in entry calls        │
│ Backpressure        │ No (unbounded)             │ Yes (overflow policies)    │
│ Guarded entries     │ No                         │ Yes (accept specific)      │
│ CPU parallelism     │ No (single thread)         │ Yes (ProcessTask)          │
└─────────────────────┴────────────────────────────┴────────────────────────────┘


WHEN TO USE EACH
================

Use h_reactor.py when:
  ✓ Building network servers/clients (TCP, sockets)
  ✓ I/O-bound applications with many connections
  ✓ Event-driven GUI backends
  ✓ Need to integrate subprocesses non-blockingly
  ✓ Simple pub/sub communication is sufficient
  ✓ Don't need return values from "tasks"

Use h_ada_task.py when:
  ✓ Need request/response pattern (caller waits for result)
  ✓ Want exception propagation back to caller
  ✓ Need CPU parallelism (ProcessTask bypasses GIL)
  ✓ Want guarded entries (state-dependent acceptance)
  ✓ Need strict flow control (backpressure)
  ✓ Building worker pools with guaranteed completion


Author: Hassan El Karouni
"""

__version__ = '1.0'
__author__ = "Hassan El Karouni"

import time
import logging
import tempfile
import os
import sys

# Import both modules
from h_reactor import (
    SchedulableObject, Reactor, PublishChannel,
    ProcessReader, ProcessIO
)
from h_ada_task import ThreadTask, ProcessTask, entry, entry_non_blocking

logging.basicConfig(level=logging.WARNING,
                    format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


def reset_reactor():
    """Reset the singleton reactor between tests."""
    Reactor._instance = None


###############################################################################
#                    EXAMPLE 1: PRODUCER-CONSUMER PATTERNS
###############################################################################

def example_1_producer_consumer():
    """
    Compare producer-consumer implementation in both models.

    h_reactor: Producer publishes, consumer subscribes. No waiting.
    h_ada_task:  Producer calls entry, blocks until consumer processes.
    """
    print("\n" + "="*70)
    print("EXAMPLE 1: Producer-Consumer Pattern")
    print("="*70)

    #---------------------------------------------------------------------------
    # h_reactor.py version: Event-driven, fire-and-forget
    #---------------------------------------------------------------------------
    print("\n--- h_reactor.py: Pub/Sub (fire-and-forget) ---\n")

    reset_reactor()
    reactor_results = []

    class ReactorBlackboard:
        DATA_CHANNEL = PublishChannel("Data")

    class ReactorProducer(SchedulableObject):
        """Produces items on a timer, doesn't wait for consumer."""
        def __init__(self):
            super().__init__()
            self.count = 0
            self.schedule_periodic(0.1, self.produce)

        def produce(self):
            self.count += 1
            print(f"  [Producer] Sending item {self.count}")
            # Fire and forget - doesn't wait for consumer
            ReactorBlackboard.DATA_CHANNEL.publish(item=self.count)
            if self.count >= 3:
                self.schedule(0.2, lambda: Reactor.stop())

    class ReactorConsumer(SchedulableObject):
        """Consumes items via subscription."""
        def __init__(self):
            super().__init__()
            ReactorBlackboard.DATA_CHANNEL.subscribe(self.on_item)

        def on_item(self, item=None):
            # Queue processing to reactor thread
            self.put(lambda: self.process(item))

        def process(self, item):
            print(f"  [Consumer] Processing item {item}")
            reactor_results.append(item)
            # Simulate processing time
            time.sleep(0.05)

    producer = ReactorProducer()
    consumer = ReactorConsumer()
    Reactor.run_until_stopped()

    print(f"  [Result] Processed: {reactor_results}")

    #---------------------------------------------------------------------------
    # h_ada_task.py version: Rendezvous, producer waits
    #---------------------------------------------------------------------------
    print("\n--- h_ada_task.py: Rendezvous (producer waits) ---\n")

    task_results = []

    class TaskConsumer(ThreadTask):
        """Consumer task that accepts items via entry."""
        def run(self):
            while not self._stop_requested:
                self.select(timeout=0.5)

        @entry
        def consume(self, item):
            """Producer BLOCKS here until this completes."""
            print(f"  [Consumer] Processing item {item}")
            time.sleep(0.05)  # Simulate work
            task_results.append(item)
            return f"OK:{item}"

        @entry
        def shutdown(self):
            self.stop()

    consumer_task = TaskConsumer("Consumer")
    consumer_task.start()
    time.sleep(0.1)

    # Producer is just the main thread calling entries
    for i in range(1, 4):
        print(f"  [Producer] Sending item {i}")
        result = consumer_task.consume(i)  # BLOCKS until processed
        print(f"  [Producer] Got confirmation: {result}")

    consumer_task.shutdown()
    consumer_task.join()

    print(f"  [Result] Processed: {task_results}")

    #---------------------------------------------------------------------------
    # Comparison
    #---------------------------------------------------------------------------
    print("\n--- Comparison ---")
    print("""
    h_reactor.py:
      - Producer doesn't wait for consumer
      - Communication via pub/sub channel
      - No return value from consumer
      - Better for: high-throughput, I/O-bound

    h_ada_task.py:
      - Producer BLOCKS until consumer processes
      - Direct @entry call with return value
      - Exception propagation to producer
      - Better for: guaranteed processing, results needed
    """)

    return True


###############################################################################
#                    EXAMPLE 2: EXCEPTION HANDLING
###############################################################################

def example_2_exception_handling():
    """
    Compare exception handling in both models.

    h_reactor: Exceptions logged, don't propagate to "caller"
    h_ada_task:  Exceptions propagate to caller
    """
    print("\n" + "="*70)
    print("EXAMPLE 2: Exception Handling")
    print("="*70)

    #---------------------------------------------------------------------------
    # h_reactor.py: Exceptions stay in reactor
    #---------------------------------------------------------------------------
    print("\n--- h_reactor.py: Exception in callback (logged, not propagated) ---\n")

    reset_reactor()
    reactor_caught = []

    class FailingTask(SchedulableObject):
        def __init__(self):
            super().__init__()
            self.schedule(0.1, self.will_fail)
            self.schedule(0.2, lambda: Reactor.stop())

        def will_fail(self):
            print("  [Task] About to raise exception...")
            try:
                raise ValueError("Reactor exception!")
            except ValueError as e:
                print(f"  [Task] Caught locally: {e}")
                reactor_caught.append(str(e))

    task = FailingTask()

    # No way to catch the exception from "outside"
    print("  [Main] Starting reactor...")
    Reactor.run_until_stopped()
    print(f"  [Main] Reactor finished, caught internally: {reactor_caught}")

    #---------------------------------------------------------------------------
    # h_ada_task.py: Exceptions propagate to caller
    #---------------------------------------------------------------------------
    print("\n--- h_ada_task.py: Exception propagates to caller ---\n")

    class FailingWorker(ThreadTask):
        def run(self):
            while not self._stop_requested:
                self.select(timeout=0.5)

        @entry
        def will_fail(self):
            print("  [Worker] About to raise exception...")
            raise ValueError("Task exception!")

        @entry
        def shutdown(self):
            self.stop()

    worker = FailingWorker("Worker")
    worker.start()
    time.sleep(0.1)

    print("  [Main] Calling will_fail()...")
    try:
        worker.will_fail()  # Exception propagates!
        print("  [Main] No exception? (unexpected)")
    except ValueError as e:
        print(f"  [Main] Caught exception: {e}")

    worker.shutdown()
    worker.join()

    #---------------------------------------------------------------------------
    # Comparison
    #---------------------------------------------------------------------------
    print("\n--- Comparison ---")
    print("""
    h_reactor.py:
      - Exceptions must be caught IN the callback
      - No propagation to "caller" (there is no caller, just the reactor)
      - Uncaught exceptions may crash the reactor

    h_ada_task.py:
      - Exceptions propagate to the caller
      - Caller can use try/except as normal
      - Task continues running after exception
    """)

    return True


###############################################################################
#                    EXAMPLE 3: REQUEST-RESPONSE
###############################################################################

def example_3_request_response():
    """
    Compare request-response patterns.

    h_reactor: Requires callback chain or pub/sub reply channel
    h_ada_task:  Natural return value from @entry
    """
    print("\n" + "="*70)
    print("EXAMPLE 3: Request-Response Pattern")
    print("="*70)

    #---------------------------------------------------------------------------
    # h_reactor.py: Need reply channel or callback
    #---------------------------------------------------------------------------
    print("\n--- h_reactor.py: Reply via pub/sub channel ---\n")

    reset_reactor()
    reactor_responses = []

    class ReactorChannels:
        REQUEST = PublishChannel("Request")
        RESPONSE = PublishChannel("Response")

    class ReactorServer(SchedulableObject):
        def __init__(self):
            super().__init__()
            ReactorChannels.REQUEST.subscribe(self.on_request)

        def on_request(self, request_id=None, value=None):
            self.put(lambda: self.handle(request_id, value))

        def handle(self, request_id, value):
            result = value * 2  # Double it
            print(f"  [Server] Request {request_id}: {value} -> {result}")
            ReactorChannels.RESPONSE.publish(request_id=request_id, result=result)

    class ReactorClient(SchedulableObject):
        def __init__(self):
            super().__init__()
            self.request_count = 0
            ReactorChannels.RESPONSE.subscribe(self.on_response)
            self.schedule(0.1, self.send_request)

        def send_request(self):
            self.request_count += 1
            print(f"  [Client] Sending request {self.request_count}")
            ReactorChannels.REQUEST.publish(
                request_id=self.request_count,
                value=self.request_count * 10
            )
            if self.request_count < 3:
                self.schedule(0.1, self.send_request)
            else:
                self.schedule(0.2, lambda: Reactor.stop())

        def on_response(self, request_id=None, result=None):
            self.put(lambda: self.handle_response(request_id, result))

        def handle_response(self, request_id, result):
            print(f"  [Client] Got response for {request_id}: {result}")
            reactor_responses.append((request_id, result))

    server = ReactorServer()
    client = ReactorClient()
    Reactor.run_until_stopped()

    print(f"  [Result] Responses: {reactor_responses}")

    #---------------------------------------------------------------------------
    # h_ada_task.py: Simple return value
    #---------------------------------------------------------------------------
    print("\n--- h_ada_task.py: Direct return value ---\n")

    task_responses = []

    class Calculator(ThreadTask):
        def run(self):
            while not self._stop_requested:
                self.select(timeout=0.5)

        @entry
        def double(self, value):
            result = value * 2
            print(f"  [Calculator] {value} -> {result}")
            return result

        @entry
        def shutdown(self):
            self.stop()

    calc = Calculator("Calculator")
    calc.start()
    time.sleep(0.1)

    for i in range(1, 4):
        value = i * 10
        print(f"  [Client] Sending {value}")
        result = calc.double(value)  # Direct return!
        print(f"  [Client] Got: {result}")
        task_responses.append((i, result))

    calc.shutdown()
    calc.join()

    print(f"  [Result] Responses: {task_responses}")

    #---------------------------------------------------------------------------
    # Comparison
    #---------------------------------------------------------------------------
    print("\n--- Comparison ---")
    print("""
    h_reactor.py:
      - Need separate request/response channels
      - Must correlate responses with requests (request_id)
      - More complex, but non-blocking

    h_ada_task.py:
      - Simple: result = task.method(args)
      - Looks like normal function call
      - Blocking, but straightforward
    """)

    return True


###############################################################################
#                    EXAMPLE 4: SUBPROCESS INTEGRATION
###############################################################################

def example_4_subprocess_integration():
    """
    Compare subprocess integration.

    h_reactor: Built-in ProcessReader/ProcessIO
    h_ada_task:  Wrap in @entry methods
    """
    print("\n" + "="*70)
    print("EXAMPLE 4: Subprocess Integration")
    print("="*70)

    #---------------------------------------------------------------------------
    # h_reactor.py: Built-in ProcessReader
    #---------------------------------------------------------------------------
    print("\n--- h_reactor.py: Built-in ProcessReader ---\n")

    reset_reactor()
    reactor_lines = []

    # Create a script that produces output
    script1 = '''
import time
for i in range(3):
    print(f"LINE:{i}", flush=True)
    time.sleep(0.05)
'''

    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        f.write(script1)
        script1_file = f.name

    class ScriptMonitor(SchedulableObject):
        def __init__(self, script_file):
            super().__init__()
            self.reader = self.schedule_process(
                ["python3", script_file],
                self.on_line
            )
            self.schedule(2, lambda: Reactor.stop())

        def on_line(self, line):
            print(f"  [Monitor] Got: {line}")
            reactor_lines.append(line)
            if len(reactor_lines) >= 3:
                self.schedule(0.1, lambda: Reactor.stop())

    try:
        monitor = ScriptMonitor(script1_file)
        Reactor.run_until_stopped()
    finally:
        os.unlink(script1_file)

    print(f"  [Result] Lines: {reactor_lines}")

    #---------------------------------------------------------------------------
    # h_ada_task.py: Wrap subprocess in @entry
    #---------------------------------------------------------------------------
    print("\n--- h_ada_task.py: Subprocess wrapped in @entry ---\n")

    import subprocess

    class CommandRunner(ThreadTask):
        def run(self):
            while not self._stop_requested:
                self.select(timeout=0.5)

        @entry
        def run_command(self, cmd):
            """Run command and return output. Caller blocks until complete."""
            print(f"  [Runner] Executing: {cmd}")
            result = subprocess.run(cmd, capture_output=True, text=True)
            return result.stdout.strip()

        @entry
        def shutdown(self):
            self.stop()

    runner = CommandRunner("Runner")
    runner.start()
    time.sleep(0.1)

    task_outputs = []
    for i in range(3):
        cmd = ["echo", f"LINE:{i}"]
        print(f"  [Main] Running command {i}")
        output = runner.run_command(cmd)  # Blocks until done
        print(f"  [Main] Got output: {output}")
        task_outputs.append(output)

    runner.shutdown()
    runner.join()

    print(f"  [Result] Outputs: {task_outputs}")

    #---------------------------------------------------------------------------
    # Comparison
    #---------------------------------------------------------------------------
    print("\n--- Comparison ---")
    print("""
    h_reactor.py:
      - Built-in ProcessReader for streaming output
      - Non-blocking: reactor continues while process runs
      - Good for long-running processes with continuous output
      - Callback-based: on_line(line) for each line

    h_ada_task.py:
      - Wrap subprocess.run in @entry method
      - Blocking: caller waits for command to complete
      - Good for run-and-get-result pattern
      - Direct return value with full output
    """)

    return True


###############################################################################
#                    EXAMPLE 5: CPU PARALLELISM
###############################################################################

def example_5_cpu_parallelism():
    """
    Compare CPU-bound work.

    h_reactor: Single-threaded, no parallelism
    h_ada_task:  ProcessTask for true parallelism
    """
    print("\n" + "="*70)
    print("EXAMPLE 5: CPU Parallelism")
    print("="*70)

    def cpu_work(n):
        """CPU-bound computation."""
        return sum(i * i for i in range(n))

    #---------------------------------------------------------------------------
    # h_reactor.py: Single-threaded (blocks reactor)
    #---------------------------------------------------------------------------
    print("\n--- h_reactor.py: CPU work blocks reactor ---\n")

    reset_reactor()
    reactor_results = []

    class CPUTask(SchedulableObject):
        def __init__(self):
            super().__init__()
            self.heartbeats = 0
            self.schedule(0.1, self.do_cpu_work)
            self.schedule_periodic(0.05, self.heartbeat)

        def heartbeat(self):
            self.heartbeats += 1
            if self.heartbeats <= 5:
                print(f"  [Heartbeat] tick {self.heartbeats}")

        def do_cpu_work(self):
            print("  [CPUTask] Starting CPU work (blocks reactor)...")
            start = time.time()
            result = cpu_work(500000)
            elapsed = time.time() - start
            print(f"  [CPUTask] Done in {elapsed:.3f}s, result={result}")
            reactor_results.append(result)
            self.schedule(0.1, lambda: Reactor.stop())

    task = CPUTask()
    Reactor.run_until_stopped()

    print(f"  [Note] Heartbeats may have gaps due to blocking")

    #---------------------------------------------------------------------------
    # h_ada_task.py: ProcessTask for true parallelism
    #---------------------------------------------------------------------------
    print("\n--- h_ada_task.py: ProcessTask (true parallelism) ---\n")

    class CPUWorker(ProcessTask):
        def run(self):
            while not self._stop_requested:
                self.select(timeout=0.5)

        @entry
        def compute(self, n):
            """Runs in separate process - true parallelism."""
            return cpu_work(n)

        @entry
        def shutdown(self):
            self.stop()

    worker = CPUWorker("CPUWorker")
    worker.start()
    time.sleep(0.2)

    print("  [Main] Calling compute() in separate process...")
    start = time.time()
    result = worker.compute(500000)
    elapsed = time.time() - start
    print(f"  [Main] Got result in {elapsed:.3f}s: {result}")

    worker.shutdown()
    worker.join()

    #---------------------------------------------------------------------------
    # Comparison
    #---------------------------------------------------------------------------
    print("\n--- Comparison ---")
    print("""
    h_reactor.py:
      - Single-threaded: CPU work blocks everything
      - Heartbeats pause during computation
      - NOT suitable for CPU-bound work

    h_ada_task.py ProcessTask:
      - Runs in separate process (bypasses GIL)
      - True parallelism: main thread not blocked*
      - Ideal for CPU-bound computations

    *Note: Caller still waits for result (rendezvous),
     but other threads/processes can run in parallel.
    """)

    return True


###############################################################################
#                    EXAMPLE 6: COMBINING BOTH MODELS
###############################################################################

def example_6_combined():
    """
    Demonstrate using both models together.

    h_reactor for I/O coordination, h_ada_task for CPU work.
    """
    print("\n" + "="*70)
    print("EXAMPLE 6: Combining Both Models")
    print("="*70)
    print("""
    Architecture:

    ┌─────────────────────────────────────────────────────────┐
    │                 h_reactor (I/O layer)                   │
    │   ┌─────────────┐  pub/sub  ┌─────────────┐           │
    │   │ DataSource  │ ───────── │ Dispatcher  │           │
    │   │ (periodic)  │           │             │           │
    │   └─────────────┘           └──────┬──────┘           │
    └────────────────────────────────────┼─────────────────────┘
                                         │ @entry call
                                         ▼
                              ┌─────────────────────┐
                              │  h_ada_task Worker    │
                              │  (ProcessTask)      │
                              │  - CPU computation  │
                              └─────────────────────┘
    """)

    reset_reactor()
    final_results = []

    # Channels for h_reactor communication
    class Channels:
        WORK = PublishChannel("Work")
        RESULT = PublishChannel("Result")

    # CPU worker using h_ada_task (separate process for parallelism)
    class ComputeWorker(ThreadTask):  # Using ThreadTask for simplicity
        def run(self):
            while not self._stop_requested:
                self.select(timeout=0.5)

        @entry
        def process(self, data):
            """Heavy computation - caller blocks until done."""
            result = sum(x * x for x in range(data * 1000))
            return result

        @entry
        def shutdown(self):
            self.stop()

    # Start the worker
    worker = ComputeWorker("Worker")
    worker.start()
    time.sleep(0.1)

    # h_reactor components
    class DataSource(SchedulableObject):
        """Generates work items periodically."""
        def __init__(self):
            super().__init__()
            self.count = 0
            self.schedule_periodic(0.1, self.generate)

        def generate(self):
            self.count += 1
            if self.count <= 3:
                print(f"  [Source] Generated work item {self.count}")
                Channels.WORK.publish(data=self.count)
            elif self.count == 4:
                self.schedule(0.3, lambda: Reactor.stop())

    class Dispatcher(SchedulableObject):
        """Dispatches work to h_ada_task worker."""
        def __init__(self, worker):
            super().__init__()
            self.worker = worker
            Channels.WORK.subscribe(self.on_work)
            Channels.RESULT.subscribe(self.on_result)

        def on_work(self, data=None):
            self.put(lambda: self.dispatch(data))

        def dispatch(self, data):
            print(f"  [Dispatcher] Sending {data} to worker...")
            # This blocks in the reactor thread - but demonstrates the pattern
            # In production, you might use a thread pool or async queue
            result = self.worker.process(data)
            print(f"  [Dispatcher] Got result: {result}")
            Channels.RESULT.publish(data=data, result=result)

        def on_result(self, data=None, result=None):
            self.put(lambda: self.handle_result(data, result))

        def handle_result(self, data, result):
            final_results.append((data, result))

    # Create h_reactor components
    source = DataSource()
    dispatcher = Dispatcher(worker)

    # Run the hybrid system
    print("\n  Starting hybrid system...\n")
    Reactor.run_until_stopped()

    # Cleanup
    worker.shutdown()
    worker.join()

    print(f"\n  [Final Results] {final_results}")

    print("""
    This example shows:
      - h_reactor handles timing and pub/sub coordination
      - h_ada_task handles actual computation with guaranteed completion
      - Results flow back through pub/sub channels

    For production use, consider:
      - Using ProcessTask for true parallelism
      - Non-blocking dispatch with callback for results
      - Thread pool for multiple concurrent computations
    """)

    return True


###############################################################################
#                    SUMMARY
###############################################################################

def print_summary():
    print("\n" + "#"*70)
    print("#" + " "*25 + "SUMMARY" + " "*36 + "#")
    print("#"*70)
    print("""
┌─────────────────────────────────────────────────────────────────────┐
│                      CHOOSING THE RIGHT MODEL                        │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  Use h_reactor.py (Event-Driven) for:                               │
│    • Network servers/clients with many connections                   │
│    • I/O-bound applications                                          │
│    • Subprocess monitoring with streaming output                     │
│    • Event-driven architectures (GUI backends, etc.)                │
│    • When you don't need return values                               │
│                                                                      │
│  Use h_ada_task.py (Rendezvous) for:                                  │
│    • Request-response patterns with return values                    │
│    • CPU-bound work requiring parallelism (ProcessTask)             │
│    • When you need exceptions to propagate                           │
│    • Worker pools with guaranteed completion                         │
│    • State machines with guarded entries                            │
│                                                                      │
│  Combine both when:                                                  │
│    • I/O layer needs to dispatch to CPU workers                     │
│    • Event coordination + heavy computation                          │
│    • Complex systems with mixed requirements                         │
│                                                                      │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  Key insight:                                                        │
│    h_reactor = "Don't call us, we'll call you" (Hollywood)          │
│    h_ada_task  = "Call us and wait for the answer" (Request-Response) │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
    """)


###############################################################################
#                    MAIN
###############################################################################

def main():
    print("\n" + "#"*70)
    print("#" + " "*15 + "h_reactor.py vs h_ada_task.py" + " "*26 + "#")
    print("#"*70)

    examples = [
        ("Producer-Consumer", example_1_producer_consumer),
        ("Exception Handling", example_2_exception_handling),
        ("Request-Response", example_3_request_response),
        ("Subprocess Integration", example_4_subprocess_integration),
        ("CPU Parallelism", example_5_cpu_parallelism),
        ("Combined Models", example_6_combined),
    ]

    passed = 0
    failed = 0

    for name, example_func in examples:
        try:
            if example_func():
                passed += 1
                print(f"\n  ✓ {name}: PASSED")
        except Exception as e:
            failed += 1
            print(f"\n  ✗ {name}: FAILED - {e}")
            import traceback
            traceback.print_exc()

        time.sleep(0.3)

    print_summary()

    print("\n" + "="*70)
    print(f"RESULTS: {passed} passed, {failed} failed")
    print("="*70)

    return failed == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
