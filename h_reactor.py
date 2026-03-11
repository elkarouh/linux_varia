"""
h_reactor.py - Event-driven reactor framework with SchedulableObject pattern.

Architecture:
    - One shared Reactor per process (singleton)
    - Multiple SchedulableObjects register with the reactor
    - Reactor handles: timed events, commands, file descriptors (select), and subprocesses

Usage:
    class MyTask(SchedulableObject):
        def __init__(self):
            super().__init__()
            self.schedule_periodic(5, self.heartbeat)

        def heartbeat(self):
            print("alive!")

    task1 = MyTask()
    task2 = MyTask()
    Reactor.run_until_stopped()  # Blocks, runs all tasks

Author: Hassan El Karouni
"""

__version__ = '0.3'
__author__ = "Hassan El Karouni"

from queue import Queue, Empty
from threading import Thread
import threading
import time
import sys
from heapq import heappush, heappop
from select import select, error as select_error
from errno import EINTR, EBADF
import socket
import logging
import traceback
import _thread
import os
from subprocess import Popen, PIPE

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s %(levelname)s %(message)s')


###################### PUBLISHER-SUBSCRIBER PATTERN #############################

class PublishChannel:
    """Simple pub/sub event channel for blackboard communication."""

    def __init__(self, name: str):
        self.name = name
        self.subscribers = []

    def subscribe(self, callback):
        if callback not in self.subscribers:
            self.subscribers.append(callback)

    def unsubscribe(self, callback):
        if callback in self.subscribers:
            self.subscribers.remove(callback)

    def publish(self, **kwargs):
        for callback in self.subscribers:
            try:
                callback(**kwargs)
            except Exception as e:
                logger.error(f"Error in subscriber {callback.__name__}: {e}")


############################# THREAD DECORATORS ###################################

def threaded_simple(fn):
    """Simple thread decorator - fire and forget."""
    def wrapper(*args, **kwargs):
        t = Thread(target=fn, args=args, kwargs=kwargs)
        t.daemon = True
        t.start()
        return t
    wrapper.__name__ = fn.__name__
    return wrapper


def threaded(fn):
    """Thread decorator that returns results via a Queue."""
    def wrap(queue, *args, **kwargs):
        queue.put(fn(*args, **kwargs))
    def wrapper(*args, **kwargs):
        queue = Queue()
        job = Thread(target=wrap, args=(queue,) + args, kwargs=kwargs)
        job.start()
        return queue
    return wrapper


############################# EVENT CLASSES ################################

class Event:
    """A one-shot timed event."""

    def __init__(self, when, callback, periodic=False):
        self.time = when
        self.func = callback
        self.periodic = periodic
        self.cancelled = False

    def __call__(self):
        if not self.cancelled:
            self.func()

    def cancel(self):
        self.cancelled = True


class PeriodicEvent(Event):
    """A repeating timed event."""

    def __init__(self, when, period, callback):
        super().__init__(when, callback, periodic=True)
        self.period = period


############################# INTERNAL PROCESSORS ################################

class TimedEventProcessor(list):
    """Manages a priority queue of timed events."""

    def run(self):
        """Run expired events, return delay until next event (or None)."""
        delay = None
        while self:
            event = self[0][1]
            when = event.time
            now = time.time()

            if now >= when:
                heappop(self)
                if not event.cancelled:
                    event()
                    if event.periodic and not event.cancelled:
                        event.time += event.period
                        self.schedule(event)
                        delay = max(0, event.period - (now - when))
            else:
                delay = max(when - now, 0.010)
                break
        return delay

    def schedule(self, event):
        heappush(self, (event.time, event))


class CommandProcessor:
    """Thread-safe command queue."""

    def __init__(self):
        self.queue = Queue()

    def run(self, timeout=None):
        """Block until a command arrives or timeout expires."""
        try:
            command = self.queue.get(block=True, timeout=timeout)
            command()
        except Empty:
            pass

    def put(self, callback):
        self.queue.put(callback)


class FileObject:
    """Wrapper for file descriptors in select()."""

    def __init__(self, obj, callback):
        self.func = callback
        self.fileno = obj.fileno

    def __call__(self):
        self.func()


############################# PROCESS READER #####################################

class ProcessReader:
    """
    Non-blocking reader for subprocess stdout.

    Uses a background thread to read lines from the subprocess and queues
    them for processing in the reactor thread. This approach works reliably
    across all platforms (unlike trying to use select() on pipes).

    Usage:
        proc = Popen(["my_command"], stdout=PIPE)
        reader = ProcessReader(proc, callback, reactor)
        # callback(line) will be called in the reactor thread for each line

        # To stop:
        reader.stop()
    """

    def __init__(self, process, callback, reactor, text=True):
        """
        Args:
            process: Popen object with stdout=PIPE
            callback: Function to call with each line of output
            reactor: Reactor instance to queue callbacks to
            text: If True, decode output as UTF-8 strings
        """
        self.process = process
        self.callback = callback
        self.reactor = reactor
        self.text = text
        self._stop_requested = False
        self._thread = Thread(target=self._reader_thread, daemon=True)
        self._thread.start()

    def _reader_thread(self):
        """Background thread that reads from process stdout."""
        try:
            stdout = self.process.stdout
            # Always read in binary mode
            for line in iter(stdout.readline, b''):
                if self._stop_requested:
                    break
                if line:
                    # Strip line endings
                    line = line.rstrip(b'\n\r')
                    # Convert to text if requested
                    if self.text:
                        line = line.decode('utf-8', errors='replace')
                    # Queue the callback to run in the reactor thread
                    self.reactor.put(lambda l=line: self.callback(l))
        except Exception as e:
            if not self._stop_requested:
                logger.error(f"ProcessReader error: {e}")
        finally:
            # Notify that process ended
            if not self._stop_requested:
                self.reactor.put(lambda: self._on_process_end())

    def _on_process_end(self):
        """Called when the process ends or stdout closes."""
        pass  # Can be overridden or connected to a callback

    def stop(self):
        """Stop reading from the process."""
        self._stop_requested = True

    def is_alive(self):
        """Check if the reader thread is still running."""
        return self._thread.is_alive()


class ProcessIO(ProcessReader):
    """
    Bidirectional communication with a subprocess.

    Extends ProcessReader to add write capability for stdin.

    Usage:
        proc = Popen(["my_command"], stdin=PIPE, stdout=PIPE)
        io = ProcessIO(proc, on_output, reactor)
        io.write("input data")

        # To stop:
        io.kill()  # or io.terminate()
    """

    def __init__(self, process, callback, reactor, text=True):
        super().__init__(process, callback, reactor, text)
        self.text = text

    def write(self, data):
        """Write data to the process stdin."""
        if self.process is None or self.process.stdin is None:
            logger.warning("No stdin pipe available")
            return False
        try:
            # Always write bytes - convert string if needed
            if isinstance(data, str):
                data = data.encode('utf-8')
            self.process.stdin.write(data)
            self.process.stdin.flush()
            return True
        except (IOError, BrokenPipeError) as e:
            logger.error(f"Write to process failed: {e}")
            return False

    def writeln(self, data):
        """Write data followed by newline to the process stdin."""
        if isinstance(data, str):
            data = data.encode('utf-8')
        return self.write(data + b'\n')

    def terminate(self):
        """Terminate the process gracefully."""
        self.stop()
        if self.process:
            self.process.terminate()

    def kill(self):
        """Kill the process immediately."""
        self.stop()
        if self.process:
            self.process.kill()

    def poll(self):
        """Check if process has terminated. Returns exit code or None."""
        return self.process.poll() if self.process else None


############################# THE REACTOR #########################################

class Reactor:
    """
    Singleton event reactor - handles timed events, commands, and I/O.

    All SchedulableObjects share this single reactor.
    """
    _instance = None
    _lock = threading.Lock()

    @classmethod
    def get(cls):
        """Get the singleton reactor instance."""
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls._Impl()
            return cls._instance

    @classmethod
    def start(cls):
        """Start the reactor (if not already running)."""
        cls.get().start()

    @classmethod
    def stop(cls):
        """Stop the reactor."""
        if cls._instance:
            cls._instance.stop()

    @classmethod
    def run_until_stopped(cls):
        """Start reactor and block until stopped (with Ctrl+C support)."""
        reactor = cls.get()
        reactor.start()
        try:
            while reactor.is_alive():
                reactor.join(timeout=1)
        except KeyboardInterrupt:
            logger.info("Ctrl+C received, stopping reactor...")
            reactor.stop()
            reactor.join(timeout=5)

    @classmethod
    def is_alive(cls):
        """Check if reactor is running."""
        return cls._instance is not None and cls._instance.is_alive()

    class _Impl(Thread):
        """Internal reactor implementation."""

        def __init__(self):
            super().__init__(name="Reactor")
            self.daemon = True
            self._stop_requested = False

            # Timed events and commands
            self.timed_events = TimedEventProcessor()
            self.commands = CommandProcessor()

            # Select-based I/O
            self.rsock, self.wsock = socket.socketpair()
            self.read_fds = [FileObject(self.rsock, lambda: self.rsock.recv(100))]
            self.write_fds = []

            self._my_started = False

        def start(self):
            """Start the reactor (idempotent)."""
            if not self._my_started:
                self._my_started = True
                super().start()

        def run(self):
            """Main event loop."""
            try:
                while not self._stop_requested:
                    # 1. Run expired timed events
                    delay = self.timed_events.run()

                    # 2. Check for I/O (non-blocking or with timeout)
                    select_timeout = min(delay, 0.1) if delay else 0.1
                    try:
                        r, w, _ = select(self.read_fds, self.write_fds, [], select_timeout)
                        for fd in r + w:
                            fd()
                    except select_error as err:
                        if err.args[0] != EINTR:
                            raise
                    except socket.error as err:
                        if err.errno != EBADF:
                            raise

                    # 3. Process commands (non-blocking)
                    try:
                        while True:
                            cmd = self.commands.queue.get_nowait()
                            cmd()
                    except Empty:
                        pass

                logger.debug("Reactor stopped")

            except BaseException as e:
                traceback.print_exc()
                logger.error(f"Reactor exception: {e}")
                _thread.interrupt_main()

        def stop(self):
            """Request reactor stop."""
            self._stop_requested = True
            self._wake()

        def _wake(self):
            """Wake up the select loop."""
            try:
                self.wsock.sendall(b"1")
            except:
                pass

        # --- Scheduling API ---

        def put(self, callback):
            """Queue a command to run in the reactor thread."""
            self.commands.put(callback)
            self._wake()

        def schedule(self, delay, callback):
            """Schedule a one-shot event."""
            ev = Event(time.time() + delay, callback)
            self.timed_events.schedule(ev)
            self._wake()
            return ev

        def schedule_periodic(self, delay, period, callback):
            """Schedule a repeating event."""
            ev = PeriodicEvent(time.time() + delay, period, callback)
            self.timed_events.schedule(ev)
            self._wake()
            return ev

        def cancel_event(self, event):
            """Cancel a scheduled event."""
            event.cancel()

        def schedule_read(self, fd, callback):
            """Register a file descriptor for read events."""
            self.read_fds.append(FileObject(fd, callback))
            self._wake()

        def schedule_write(self, fd, callback):
            """Register a file descriptor for write events."""
            self.write_fds.append(FileObject(fd, callback))
            self._wake()

        def unschedule_read(self, fd):
            """Unregister a file descriptor from read events."""
            self.read_fds = [f for f in self.read_fds if f.fileno() != fd.fileno()]
            self._wake()

        def unschedule_write(self, fd):
            """Unregister a file descriptor from write events."""
            self.write_fds = [f for f in self.write_fds if f.fileno() != fd.fileno()]
            self._wake()


############################# SCHEDULABLE OBJECT #################################

class SchedulableObject:
    """
    Base class for objects that participate in the reactor event loop.

    Provides convenient methods to schedule events, all of which run
    in the reactor thread (single-threaded execution model).

    Usage:
        class MyTask(SchedulableObject):
            def __init__(self):
                super().__init__()
                self.schedule_periodic(5, self.heartbeat)

            def heartbeat(self):
                print("alive!")

        task = MyTask()
        Reactor.run_until_stopped()
    """

    def __init__(self):
        self._reactor = Reactor.get()
        self._events = []  # Track our events for cleanup
        self._processes = []  # Track subprocess readers for cleanup

    @property
    def reactor(self):
        """Access the shared reactor."""
        return self._reactor

    def put(self, callback):
        """Queue a callback to run in the reactor thread."""
        self._reactor.put(callback)

    def schedule(self, delay, callback):
        """Schedule a one-shot callback after delay seconds."""
        ev = self._reactor.schedule(delay, callback)
        self._events.append(ev)
        return ev

    def schedule_periodic(self, period, callback, delay=0):
        """Schedule a repeating callback every period seconds."""
        ev = self._reactor.schedule_periodic(delay, period, callback)
        self._events.append(ev)
        return ev

    def cancel_event(self, event):
        """Cancel a scheduled event."""
        self._reactor.cancel_event(event)
        if event in self._events:
            self._events.remove(event)

    def cancel_all_events(self):
        """Cancel all events scheduled by this object."""
        for ev in self._events:
            ev.cancel()
        self._events.clear()

    def schedule_read(self, fd, callback):
        """Register for read events on a file descriptor."""
        self._reactor.schedule_read(fd, callback)

    def schedule_write(self, fd, callback):
        """Register for write events on a file descriptor."""
        self._reactor.schedule_write(fd, callback)

    def unschedule_read(self, fd):
        """Unregister from read events."""
        self._reactor.unschedule_read(fd)

    def unschedule_write(self, fd):
        """Unregister from write events."""
        self._reactor.unschedule_write(fd)

    def schedule_process(self, process_or_cmd, callback, text=True, bidirectional=False):
        """
        Schedule reading from a subprocess.

        The callback will be called in the reactor thread for each line
        of output from the process.

        Args:
            process_or_cmd: Either a Popen object or a command list to execute
            callback: Function(line) called for each line of output
            text: If True, decode output as text (default True)
            bidirectional: If True, return ProcessIO for write capability

        Returns:
            ProcessReader or ProcessIO object

        Example:
            # Simple: just read output
            reader = self.schedule_process(["ls", "-la"], self.on_output)

            # Bidirectional: read and write
            io = self.schedule_process(
                ["python", "script.py"],
                self.on_output,
                bidirectional=True
            )
            io.writeln("command")
        """
        if isinstance(process_or_cmd, list):
            # It's a command, create the Popen
            # Note: We always use binary mode for the pipes and handle text
            # conversion ourselves in ProcessReader/ProcessIO for more control
            if bidirectional:
                process = Popen(process_or_cmd, stdin=PIPE, stdout=PIPE, stderr=PIPE)
            else:
                process = Popen(process_or_cmd, stdout=PIPE, stderr=PIPE)
        else:
            process = process_or_cmd

        if bidirectional:
            reader = ProcessIO(process, callback, self._reactor, text)
        else:
            reader = ProcessReader(process, callback, self._reactor, text)

        self._processes.append(reader)
        return reader

    def stop_all_processes(self):
        """Stop all subprocess readers managed by this object."""
        for reader in self._processes:
            reader.stop()
            if hasattr(reader, 'kill'):
                reader.kill()
        self._processes.clear()


########################################## TESTING ##################################

if __name__ == "__main__":
    import tempfile

    # Reduce noise
    logging.getLogger(__name__).setLevel(logging.WARNING)

    def reset_reactor():
        """Reset the singleton reactor between tests."""
        Reactor._instance = None

    #------------------------------------------------------------------
    # TEST 1: Basic SchedulableObject pattern
    #------------------------------------------------------------------
    def run_test_1_basic_pattern():
        """Test 1: Basic pub/sub with SchedulableObject"""
        print("\n" + "="*60)
        print("TEST 1: Basic SchedulableObject pattern")
        print("="*60)

        reset_reactor()
        results = []

        class Blackboard:
            CHANNEL_1 = PublishChannel("Channel 1")

        class LogicalThreadA(SchedulableObject):
            def __init__(self):
                super().__init__()
                self.count = 0
                self.schedule_periodic(0.2, self.periodic_activity)

            def periodic_activity(self):
                self.count += 1
                print(f"  [A] Heartbeat #{self.count}")
                Blackboard.CHANNEL_1.publish(source="A", count=self.count)
                if self.count >= 3:
                    Reactor.stop()

        class LogicalThreadB(SchedulableObject):
            def __init__(self):
                super().__init__()
                Blackboard.CHANNEL_1.subscribe(self.on_channel1)

            def on_channel1(self, source=None, count=None, **kw):
                self.put(lambda: self.handle_message(source, count))

            def handle_message(self, source, count):
                print(f"  [B] Received from {source}: count={count}")
                results.append((source, count))

        a = LogicalThreadA()
        b = LogicalThreadB()

        Reactor.run_until_stopped()

        assert len(results) == 3, f"Expected 3 results, got {len(results)}"
        assert results[-1] == ("A", 3)

        print("TEST 1: PASSED ✓")
        return True

    #------------------------------------------------------------------
    # TEST 2: Simple process reader (one-way)
    #------------------------------------------------------------------
    def run_test_2_simple_process():
        """Test 2: Read output from a subprocess"""
        print("\n" + "="*60)
        print("TEST 2: Simple process reader")
        print("="*60)

        reset_reactor()
        results = []

        class OutputReader(SchedulableObject):
            def __init__(self):
                super().__init__()
                # Run a simple command that produces output
                self.reader = self.schedule_process(
                    ["echo", "-e", "line1\nline2\nline3"],
                    self.on_output
                )
                # Safety timeout
                self.schedule(2, lambda: Reactor.stop())

            def on_output(self, line):
                print(f"  [READER] Got: {line!r}")
                results.append(line)
                if len(results) >= 3:
                    self.schedule(0.1, lambda: Reactor.stop())

        reader = OutputReader()
        Reactor.run_until_stopped()

        # Note: echo -e may behave differently on different systems
        # The important thing is we received output
        assert len(results) > 0, "Expected to receive some output"
        print(f"  Received {len(results)} lines")

        print("TEST 2: PASSED ✓")
        return True

    #------------------------------------------------------------------
    # TEST 3: Bidirectional process I/O
    #------------------------------------------------------------------
    def run_test_3_bidirectional():
        """Test 3: Bidirectional communication with subprocess"""
        print("\n" + "="*60)
        print("TEST 3: Bidirectional process I/O")
        print("="*60)

        reset_reactor()
        results = []

        # Create a simple Python echo script
        script = '''
import sys
for line in sys.stdin:
    line = line.strip()
    if line == "quit":
        break
    print(f"ECHO: {line}", flush=True)
'''

        class EchoClient(SchedulableObject):
            def __init__(self, script_file):
                super().__init__()
                self.messages_sent = 0
                self.io = self.schedule_process(
                    ["python3", script_file],
                    self.on_response,
                    bidirectional=True
                )
                # Start sending after a short delay
                self.schedule(0.1, self.send_next)
                # Safety timeout
                self.schedule(5, lambda: Reactor.stop())

            def send_next(self):
                messages = ["Hello", "World", "quit"]
                if self.messages_sent < len(messages):
                    msg = messages[self.messages_sent]
                    print(f"  [CLIENT] Sending: {msg}")
                    self.io.writeln(msg)
                    self.messages_sent += 1

            def on_response(self, line):
                print(f"  [CLIENT] Received: {line}")
                results.append(line)
                if len(results) >= 2:
                    # Got both echo responses, now quit
                    self.io.writeln("quit")
                    self.schedule(0.2, lambda: Reactor.stop())
                else:
                    self.schedule(0.1, self.send_next)

        # Write script to temp file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(script)
            script_file = f.name

        try:
            client = EchoClient(script_file)
            Reactor.run_until_stopped()

            assert len(results) == 2, f"Expected 2 results, got {len(results)}"
            assert "ECHO: Hello" in results[0]
            assert "ECHO: World" in results[1]
        finally:
            os.unlink(script_file)

        print("TEST 3: PASSED ✓")
        return True

    #------------------------------------------------------------------
    # TEST 4: Long-running process monitor
    #------------------------------------------------------------------
    def run_test_4_process_monitor():
        """Test 4: Monitor a continuously-producing process"""
        print("\n" + "="*60)
        print("TEST 4: Long-running process monitor")
        print("="*60)

        reset_reactor()
        results = []

        # Script that produces output over time
        script = '''
import time
import sys
for i in range(5):
    print(f"STATUS: tick {i}", flush=True)
    time.sleep(0.1)
'''

        class ProcessMonitor(SchedulableObject):
            def __init__(self, script_file):
                super().__init__()
                self.reader = self.schedule_process(
                    ["python3", script_file],
                    self.on_status
                )
                # Safety timeout
                self.schedule(3, lambda: Reactor.stop())

            def on_status(self, line):
                print(f"  [MONITOR] {line}")
                results.append(line)
                if len(results) >= 5:
                    self.schedule(0.1, lambda: Reactor.stop())

        # Write script to temp file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(script)
            script_file = f.name

        try:
            monitor = ProcessMonitor(script_file)
            Reactor.run_until_stopped()

            assert len(results) == 5, f"Expected 5 results, got {len(results)}"
            assert all("STATUS:" in r for r in results)
        finally:
            os.unlink(script_file)

        print("TEST 4: PASSED ✓")
        return True

    #------------------------------------------------------------------
    # TEST 5: Process with pub/sub integration
    #------------------------------------------------------------------
    def run_test_5_process_pubsub():
        """Test 5: Process output triggers pub/sub events"""
        print("\n" + "="*60)
        print("TEST 5: Process with pub/sub integration")
        print("="*60)

        reset_reactor()
        alerts = []

        class Blackboard:
            ALERT_CHANNEL = PublishChannel("Alerts")

        # Script that produces different types of output
        script = '''
import time
print("INFO: Starting up", flush=True)
print("WARNING: Low memory", flush=True)
print("ERROR: Connection failed", flush=True)
print("INFO: Shutting down", flush=True)
'''

        class LogProcessor(SchedulableObject):
            """Reads log output and publishes alerts for errors/warnings."""
            def __init__(self, script_file):
                super().__init__()
                self.reader = self.schedule_process(
                    ["python3", script_file],
                    self.on_log_line
                )
                self.schedule(2, lambda: Reactor.stop())

            def on_log_line(self, line):
                print(f"  [LOG] {line}")
                if "ERROR" in line or "WARNING" in line:
                    Blackboard.ALERT_CHANNEL.publish(severity="HIGH", message=line)

        class AlertHandler(SchedulableObject):
            """Listens for alerts and takes action."""
            def __init__(self):
                super().__init__()
                Blackboard.ALERT_CHANNEL.subscribe(self.on_alert)

            def on_alert(self, severity=None, message=None, **kw):
                self.put(lambda: self.handle_alert(severity, message))

            def handle_alert(self, severity, message):
                print(f"  [ALERT] {severity}: {message}")
                alerts.append(message)
                if len(alerts) >= 2:
                    self.schedule(0.1, lambda: Reactor.stop())

        # Write script to temp file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(script)
            script_file = f.name

        try:
            handler = AlertHandler()
            processor = LogProcessor(script_file)
            Reactor.run_until_stopped()

            assert len(alerts) == 2, f"Expected 2 alerts, got {len(alerts)}"
            assert any("WARNING" in a for a in alerts)
            assert any("ERROR" in a for a in alerts)
        finally:
            os.unlink(script_file)

        print("TEST 5: PASSED ✓")
        return True

    #------------------------------------------------------------------
    # TEST 6: Calculator co-process
    #------------------------------------------------------------------
    def run_test_6_calculator():
        """Test 6: Interactive calculator co-process"""
        print("\n" + "="*60)
        print("TEST 6: Interactive calculator co-process")
        print("="*60)

        reset_reactor()
        results = []

        # Simple calculator script
        script = '''
import sys
for line in sys.stdin:
    line = line.strip()
    if line == "quit":
        break
    try:
        result = eval(line)
        print(f"RESULT: {result}", flush=True)
    except Exception as e:
        print(f"ERROR: {e}", flush=True)
'''

        class Calculator(SchedulableObject):
            def __init__(self, script_file):
                super().__init__()
                self.expressions = ["2 + 2", "10 * 5", "100 / 4", "quit"]
                self.expr_idx = 0
                self.io = self.schedule_process(
                    ["python3", script_file],
                    self.on_result,
                    bidirectional=True
                )
                self.schedule(0.1, self.send_expression)
                self.schedule(5, lambda: Reactor.stop())

            def send_expression(self):
                if self.expr_idx < len(self.expressions):
                    expr = self.expressions[self.expr_idx]
                    print(f"  [CALC] Sending: {expr}")
                    self.io.writeln(expr)
                    self.expr_idx += 1

            def on_result(self, line):
                print(f"  [CALC] Got: {line}")
                results.append(line)
                if len(results) >= 3:
                    self.io.writeln("quit")
                    self.schedule(0.2, lambda: Reactor.stop())
                else:
                    self.schedule(0.1, self.send_expression)

        # Write script to temp file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(script)
            script_file = f.name

        try:
            calc = Calculator(script_file)
            Reactor.run_until_stopped()

            assert len(results) == 3, f"Expected 3 results, got {len(results)}"
            assert "4" in results[0]   # 2+2
            assert "50" in results[1]  # 10*5
            assert "25" in results[2]  # 100/4
        finally:
            os.unlink(script_file)

        print("TEST 6: PASSED ✓")
        return True

    #------------------------------------------------------------------
    # TEST 7: Data pipeline
    #------------------------------------------------------------------
    def run_test_7_data_pipeline():
        """Test 7: Multi-stage data processing pipeline"""
        print("\n" + "="*60)
        print("TEST 7: Data processing pipeline")
        print("="*60)

        reset_reactor()
        final_results = []

        # Stage 1: Generate data
        generator_script = '''
for i in range(3):
    print(f"DATA:{i}:{i*10}", flush=True)
'''

        # Stage 2: Transform data (double values)
        transformer_script = '''
import sys
for line in sys.stdin:
    line = line.strip()
    if line.startswith("DATA:"):
        _, idx, val = line.split(":")
        new_val = int(val) * 2
        print(f"TRANSFORMED:{idx}:{new_val}", flush=True)
    elif line == "DONE":
        break
'''

        class DataPipeline(SchedulableObject):
            def __init__(self, gen_script, trans_script):
                super().__init__()
                self.pending_data = []

                # Start transformer first (it waits for input)
                self.transformer = self.schedule_process(["python3", trans_script], self.on_transformed, bidirectional=True)

                # Start generator
                self.schedule(0.1, lambda: self._start_generator(gen_script))
                self.schedule(5, lambda: Reactor.stop())

            def _start_generator(self, script):
                self.generator = self.schedule_process(["python3", script], self.on_generated)

            def on_generated(self, line):
                print(f"  [GEN] {line}")
                # Forward to transformer
                self.transformer.writeln(line)
                self.pending_data.append(line)
                if len(self.pending_data) >= 3:
                    self.schedule(0.2, lambda: self.transformer.writeln("DONE"))

            def on_transformed(self, line):
                print(f"  [TRANS] {line}")
                final_results.append(line)
                if len(final_results) >= 3:
                    self.schedule(0.1, lambda: Reactor.stop())

        # Write scripts to temp files
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(generator_script)
            gen_file = f.name

        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(transformer_script)
            trans_file = f.name

        try:
            pipeline = DataPipeline(gen_file, trans_file)
            Reactor.run_until_stopped()

            assert len(final_results) == 3, f"Expected 3 results, got {len(final_results)}"
            # Verify transformation (values should be doubled)
            assert "0" in final_results[0]   # 0*2 = 0
            assert "20" in final_results[1]  # 10*2 = 20
            assert "40" in final_results[2]  # 20*2 = 40
        finally:
            os.unlink(gen_file)
            os.unlink(trans_file)

        print("TEST 7: PASSED ✓")
        return True

    #------------------------------------------------------------------
    # MAIN
    #------------------------------------------------------------------
    def main():
        print("\n" + "#"*60)
        print("#" + " "*15 + "REACTOR TESTS" + " "*30 + "#")
        print("#"*60)

        tests = [
            ("Basic Pattern", run_test_1_basic_pattern),
            ("Simple Process", run_test_2_simple_process),
            ("Bidirectional I/O", run_test_3_bidirectional),
            ("Process Monitor", run_test_4_process_monitor),
            ("Process + Pub/Sub", run_test_5_process_pubsub),
            ("Calculator Co-process", run_test_6_calculator),
            ("Data Pipeline", run_test_7_data_pipeline),
        ]

        passed = 0
        failed = 0

        for name, test_func in tests:
            try:
                if test_func():
                    passed += 1
            except Exception as e:
                print(f"TEST FAILED: {name}")
                print(f"  Error: {e}")
                traceback.print_exc()
                failed += 1

            time.sleep(0.3)

        print("\n" + "="*60)
        print(f"RESULTS: {passed} passed, {failed} failed")
        print("="*60)

        return failed == 0

    success = main()
    sys.exit(0 if success else 1)
