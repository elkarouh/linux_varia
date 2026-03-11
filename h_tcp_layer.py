#!/usr/bin/env python3
"""
TCP Layer - Simple TCP client/server framework using SchedulableObject pattern.

This module provides abstract base classes for building TCP applications:
- TCP_Application: Base class with buffered send/receive (extends SchedulableObject)
- TCP_Client: Client with auto-reconnect support
- TCP_RequestHandler: Server-side client handler
- TCP_Server: Multi-client TCP server

Users must override: connected(), reconstruct_msg(), process_msg(), disconnected()

All TCP objects share the singleton Reactor for event handling.
"""
__version__ = '0.3'
__author__ = "Hassan El Karouni"

import socket
import time
import struct
import threading
from errno import (EINPROGRESS, EALREADY, EISCONN, EBADF, EWOULDBLOCK, EHOSTUNREACH,
                   ECONNRESET, ENOTCONN, ESHUTDOWN, EAGAIN, ECONNREFUSED)
import errno
import sys
import logging

from h_reactor import SchedulableObject, Reactor, PublishChannel

logger = logging.getLogger(__name__)


###########################################################################
#                     RECORD MARKING FUNCTIONS
###########################################################################

def add_record_marker(s):
    """Add a 4-byte record marker (version byte + 24-bit length) to a message."""
    if isinstance(s, str):
        s = s.encode('utf-8')
    assert len(s) < 2**24 - 4, "MESSAGE TOO LONG FOR RECORD-MARKING"
    return b'\x01' + struct.pack("!I", len(s) + 4)[1:4] + s


def remove_record_marker(data):
    """Remove record marker and return (message, rest). If data too short, returns (None, data)."""
    if isinstance(data, str):
        data = data.encode('utf-8')
    if len(data) < 4:
        return None, data
    total_length, = struct.unpack("!I", b'\x00' + data[1:4])
    if len(data) < total_length:
        return None, data
    if total_length == 0:
        return None, b""
    return data[4:total_length], data[total_length:]


###########################################################################
#                     TCP APPLICATION BASE CLASS
###########################################################################

class TCP_Application(SchedulableObject):
    """
    Base class for TCP applications using the reactor pattern.

    Inherits from SchedulableObject to get access to the shared Reactor.
    """

    def __init__(self, sock):
        super().__init__()
        self._sock = sock
        self.raw_rx_data = b""
        self.raw_tx_data = b""
        self.timer = None
        self.write_is_pending = False
        self.is_connected = False

    def receive_data(self):
        """Called when data is available on the socket."""
        if not self.is_connected:
            logger.debug("Rcv: not connected")
            return
        if self._sock is None:
            return
        try:
            data = self._sock.recv(0xFFFFFFF)
        except socket.error as why:
            if why.errno not in [EWOULDBLOCK, EAGAIN]:
                self.close()
            return
        if not data:
            self.close()
            return
        data = self.raw_rx_data + data
        messages, self.raw_rx_data = self.reconstruct_msg(data)
        for msg in messages:
            self._process_msg(msg)

    def _process_msg(self, msg):
        """Called by reconstruct_msg when a message has been completely received."""
        self.timer = None
        self.process_msg(msg)

    def delete_channel(self):
        """Clean up the socket and unregister from reactor."""
        if self._sock is not None:
            self.unschedule_read(self._sock)
            self.is_connected = False
            try:
                self._sock.close()
            except:
                pass
            finally:
                self._sock = None

    def close(self):
        """Close the connection, optionally reconnecting."""
        reconnecting = self.disconnected()
        if self.write_is_pending:
            self.unschedule_write(self._sock)
            self.write_is_pending = False
        if not reconnecting:
            self.delete_channel()

    def _use_big_buffers(self):
        """Configure socket for large buffers."""
        self._sock.setsockopt(
            socket.SOL_SOCKET, socket.SO_SNDBUF,
            struct.pack("L", 0xFFFFFFFF))
        self._sock.setsockopt(
            socket.SOL_SOCKET, socket.SO_RCVBUF,
            struct.pack("L", 0xFFFFFFFF))

    def send_msg(self, data=b"", timeout=0):
        """Send a message, optionally with a timeout for response."""
        if not self.is_connected or self._sock is None:
            return
        if isinstance(data, str):
            data = data.encode('utf-8')
        msg_len = len(data)
        if msg_len == 0:
            return
        if msg_len > 65535:
            raise Exception("message too long")
        if timeout:
            self.timer = self.schedule(timeout, lambda: self._timeout(data))
        try:
            self.raw_send(data)
        except socket.error as value:
            logger.error("Error condition: %s", value)
            self.delete_channel()

    def _timeout(self, msg):
        """Handle message timeout."""
        if self.timer:
            self.timer = None
            self.timeout(msg)

    def timeout(self, msg):
        """Override to handle timeout. Called when no response received."""
        raise Warning("pure virtual function to be overridden in derived class")

    def raw_send(self, data, close_when_done=False):
        """Implements a buffered send mechanism."""
        if not self._sock:
            return
        if isinstance(data, str):
            data = data.encode('utf-8')
        data = self.raw_tx_data + data
        try:
            bytes_sent = self._sock.send(data)
        except socket.error as why:
            if why.errno == EBADF:
                raise
            if why.errno != EWOULDBLOCK:
                logger.error("%s %s", why, errno.errorcode[why.errno])
                raise
            bytes_sent = 0
        self.raw_tx_data = data[bytes_sent:]
        if bytes_sent < len(data):
            if not self.write_is_pending:
                self.schedule_write(self._sock,
                                    lambda: self.raw_send(b"", close_when_done))
                self.write_is_pending = True
            else:
                logger.debug("Not everything was sent but we already scheduled a write")
        elif self.write_is_pending:
            self.unschedule_write(self._sock)
            self.write_is_pending = False
            if close_when_done:
                self.close()
        return bytes_sent

    # --- Abstract methods to override ---

    def connected(self):
        """Called when connection is established. Override this."""
        raise NotImplementedError("Please override connected()")

    def reconstruct_msg(self, data):
        """Parse raw bytes into messages. Override this."""
        raise NotImplementedError("Please override reconstruct_msg()")

    def process_msg(self, msg):
        """Handle a complete message. Override this."""
        raise NotImplementedError("Please override process_msg()")

    def disconnected(self):
        """Called on disconnect. Return True to auto-reconnect. Override this."""
        raise NotImplementedError("Please override disconnected()")


###########################################################################
#                     TCP CLIENT
###########################################################################

class TCP_Client(TCP_Application):
    """
    TCP Client with auto-reconnect support.

    Subclass this and override:
    - connected(): Called when connection is established
    - reconstruct_msg(data): Parse raw bytes into messages
    - process_msg(msg): Handle a complete message
    - disconnected(): Called on disconnect, return True to auto-reconnect

    Example:
        class MyClient(TCP_Client):
            def connected(self):
                print("Connected!")
                self.send_msg(add_record_marker(b"Hello"))

            def reconstruct_msg(self, data):
                messages = []
                while True:
                    msg, data = remove_record_marker(data)
                    if msg is None:
                        break
                    messages.append(msg)
                return messages, data

            def process_msg(self, msg):
                print(f"Received: {msg}")

            def disconnected(self):
                print("Disconnected")
                return False  # or True to auto-reconnect
    """

    def __init__(self, server_address, name="UNNAMED", connection_timeout=20):
        super().__init__(sock=None)
        self.connection_timeout = connection_timeout
        self.router_ip_address = server_address
        self.name = name
        self.setup_connection()

    def setup_connection(self):
        """Create socket and initiate connection."""
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.setblocking(0)
        self.is_connected = False
        self.i = 0
        self.try_connect()

    def reconnect(self):
        """Attempt to reconnect to the server."""
        self.delete_channel()
        self.setup_connection()
        return True

    def try_connect(self):
        """Non-blocking connect with retry."""
        if self._sock is None:
            logger.debug("socket destroyed, not connecting")
            return
        try:
            error_code = self._sock.connect_ex(self.router_ip_address)
        except Exception as e:
            logger.error("connection to %s (%s) failed: UNKNOWN HOST",
                        self.router_ip_address, self.name)
            return
        if error_code in (EINPROGRESS, EALREADY, EWOULDBLOCK, ECONNREFUSED, EHOSTUNREACH):
            self.i += 1
            self.schedule(self.connection_timeout, lambda: self.try_connect())
            return
        elif error_code not in (0, EISCONN):
            logger.error("%s: Unable to connect to %s, ERROR CODE=%s",
                        self.name, self.router_ip_address, error_code)
            logger.error("EXITING")
            sys.exit(error_code)
        self.is_connected = True
        self.schedule_read(self._sock, lambda: self.receive_data())
        self._use_big_buffers()
        self.connected()


###########################################################################
#                     TCP REQUEST HANDLER (Server-side client)
###########################################################################

class TCP_RequestHandler(TCP_Application):
    """
    Server-side client handler, created by TCP_Server for each connection.

    Subclass this and override:
    - connected(): Called when client connects
    - reconstruct_msg(data): Parse raw bytes into messages
    - process_msg(msg): Handle a complete message
    - disconnected(): Called on disconnect

    Attributes:
        peer_address: tuple (ip, port) of the connected client
        parent: Reference to the TCP_Server instance

    Example:
        class MyHandler(TCP_RequestHandler):
            def connected(self):
                print(f"Client connected from {self.peer_address}")

            def reconstruct_msg(self, data):
                messages = []
                while True:
                    msg, data = remove_record_marker(data)
                    if msg is None:
                        break
                    messages.append(msg)
                return messages, data

            def process_msg(self, msg):
                print(f"Received: {msg}")
                self.raw_send(add_record_marker(b"ECHO:" + msg))

            def disconnected(self):
                print(f"Client {self.peer_address} disconnected")
                return False
    """

    def __init__(self, parent, sock, peer_addr, name="UNNAMED REQUEST HANDLER"):
        sock.setblocking(0)
        super().__init__(sock=sock)
        self.name = name
        self.peer_address = peer_addr
        self.router_ip_address = parent.ip_address
        self.parent = parent
        self.is_connected = True
        self.schedule_read(self._sock, lambda: self.receive_data())
        self._use_big_buffers()
        self.connected()

    def delete_channel(self):
        """Clean up and remove from parent's client list."""
        if self._sock:
            try:
                self.parent.clients.remove(self)
            except ValueError:
                pass
            TCP_Application.delete_channel(self)


###########################################################################
#                     TCP SERVER
###########################################################################

class TCP_Server(SchedulableObject):
    """
    Multi-client TCP server.

    Creates a TCP_RequestHandler for each incoming connection.

    Example:
        class MyHandler(TCP_RequestHandler):
            def connected(self):
                print(f"Client from {self.peer_address}")
            def reconstruct_msg(self, data):
                # ... parse messages
            def process_msg(self, msg):
                self.raw_send(b"OK")
            def disconnected(self):
                return False

        server = TCP_Server(MyHandler, ("0.0.0.0", 8080))
        Reactor.run_until_stopped()
    """

    def __init__(self, tcp_request_handler_class, ip_address=None):
        super().__init__()
        self.tcp_request_handler_class = tcp_request_handler_class
        self.ip_address = ip_address
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

        try:
            self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        except socket.error:
            logger.error("error in setsockopt call")

        if not ip_address:
            ip_address = ("", 9080)

        self.server_socket.bind(ip_address)
        self.server_socket.listen(5)
        self.server_socket.setblocking(0)

        self.schedule_read(self.server_socket, lambda: self.accept())
        self.clients = []

    def accept(self):
        """Accept incoming connections."""
        try:
            client_socket, peer_addr = self.server_socket.accept()
        except socket.error as e:
            logger.warning("accept error: %s", e)
            return
        except TypeError as e:
            logger.warning("accept type error: %s", e)
            return
        else:
            new_client = self.create_client(client_socket, peer_addr)
            if new_client is not None:
                self.clients.append(new_client)

    def delete_channel(self):
        """Clean up server socket and all clients."""
        if self.server_socket:
            self.unschedule_read(self.server_socket)
            try:
                self.server_socket.shutdown(socket.SHUT_RDWR)
            except:
                pass
            self.server_socket.close()
            for client in self.clients:
                client.delete_channel()
            self.server_socket = None

    def close(self):
        """Shutdown the server."""
        logger.info("Shutting down server")
        self.delete_channel()

    def create_client(self, client_socket, peer_addr):
        """Create a handler for a new client. Override to add filtering."""
        return self.tcp_request_handler_class(self, client_socket, peer_addr)


###########################################################################
#                     TESTING
###########################################################################

if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG,
                        format='%(asctime)s %(levelname)s %(message)s')

    # Reduce logging noise for tests
    logging.getLogger(__name__).setLevel(logging.WARNING)

    # Test configuration
    PORT = 8765
    HOST = '127.0.0.1'
    TEST_TIMEOUT = 10  # seconds

    # Test results tracking
    class TestResults:
        def __init__(self):
            self.lock = threading.Lock()
            self.server_received = []
            self.client_received = {}  # client_id -> list of messages
            self.errors = []

        def add_server_msg(self, msg, peer):
            with self.lock:
                self.server_received.append((msg, peer))
                print(f"  [SERVER] Received from {peer}: {msg[:50]}{'...' if len(msg) > 50 else ''} ({len(msg)} bytes)")

        def add_client_msg(self, client_id, msg):
            with self.lock:
                if client_id not in self.client_received:
                    self.client_received[client_id] = []
                self.client_received[client_id].append(msg)
                print(f"  [CLIENT-{client_id}] Received: {msg[:50]}{'...' if len(msg) > 50 else ''} ({len(msg)} bytes)")

        def add_error(self, error):
            with self.lock:
                self.errors.append(error)
                print(f"  [ERROR] {error}")

        def clear(self):
            with self.lock:
                self.server_received.clear()
                self.client_received.clear()
                self.errors.clear()

    results = TestResults()

    def reset_reactor():
        """Reset the singleton reactor between tests."""
        Reactor._instance = None

    #------------------------------------------------------------------
    # RECORD-MARKING PROTOCOL HANDLERS
    #------------------------------------------------------------------

    class RecordMarkingHandler(TCP_RequestHandler):
        """Server-side handler using record-marking protocol"""

        def __init__(self, parent, sock, peer_addr):
            self.message_count = 0
            self.max_messages = getattr(parent, 'max_messages_per_client', 3)
            super().__init__(parent, sock, peer_addr)

        def connected(self):
            pass  # Nothing to do on connect

        def reconstruct_msg(self, data):
            """Parse messages using record-marking"""
            messages = []
            while True:
                msg, data = remove_record_marker(data)
                if msg is None:
                    break
                messages.append(msg)
            return messages, data

        def process_msg(self, msg):
            self.message_count += 1
            results.add_server_msg(msg, self.peer_address)

            # Echo back with server prefix
            response = add_record_marker(b"ECHO:" + msg)
            self.raw_send(response)

            # Close after max messages
            if self.message_count >= self.max_messages:
                print(f"  [SERVER] Client {self.peer_address} reached max messages, closing")
                self.schedule(0.1, lambda: self.close())

        def disconnected(self):
            print(f"  [SERVER] Client {self.peer_address} disconnected")
            return False


    class RecordMarkingClient(TCP_Client):
        """Test client using record-marking protocol"""

        def __init__(self, server, client_id, messages_to_send):
            self.client_id = client_id
            self.messages_to_send = messages_to_send
            self.messages_sent = 0
            self.messages_received = 0
            super().__init__(server, name=f"Client-{client_id}",
                            connection_timeout=0.5)

        def connected(self):
            print(f"  [CLIENT-{self.client_id}] Connected to server")
            self.send_next_message()

        def send_next_message(self):
            if self.messages_sent < len(self.messages_to_send):
                msg = self.messages_to_send[self.messages_sent]
                print(f"  [CLIENT-{self.client_id}] Sending: {msg[:50]}{'...' if len(msg) > 50 else ''}")
                data = add_record_marker(msg)
                self.raw_send(data)
                self.messages_sent += 1

        def reconstruct_msg(self, data):
            """Parse messages using record-marking"""
            messages = []
            while True:
                msg, data = remove_record_marker(data)
                if msg is None:
                    break
                messages.append(msg)
            return messages, data

        def process_msg(self, response):
            self.messages_received += 1
            results.add_client_msg(self.client_id, response)

            # Send next message after receiving response
            if self.messages_sent < len(self.messages_to_send):
                self.schedule(0.1, lambda: self.send_next_message())
            else:
                print(f"  [CLIENT-{self.client_id}] All messages exchanged")

        def disconnected(self):
            print(f"  [CLIENT-{self.client_id}] Disconnected")
            return False


    #------------------------------------------------------------------
    # LINE-BASED PROTOCOL HANDLERS (CRLF delimiter)
    #------------------------------------------------------------------

    class LineHandler(TCP_RequestHandler):
        """Server-side handler using line-based (CRLF) protocol"""

        def __init__(self, parent, sock, peer_addr):
            self.message_count = 0
            super().__init__(parent, sock, peer_addr)

        def connected(self):
            pass

        def reconstruct_msg(self, data):
            """Parse messages delimited by CRLF"""
            messages = []
            while True:
                # Look for CRLF or LF
                idx = data.find(b"\r\n")
                if idx == -1:
                    idx = data.find(b"\n")
                if idx == -1:
                    break
                messages.append(data[:idx])
                # Skip the delimiter
                if data[idx:idx+2] == b"\r\n":
                    data = data[idx+2:]
                else:
                    data = data[idx+1:]
            return messages, data

        def process_msg(self, msg):
            self.message_count += 1
            results.add_server_msg(msg, self.peer_address)
            # Send response with CRLF
            self.raw_send(b"OK:" + msg + b"\r\n")
            if self.message_count >= 2:
                self.schedule(0.1, lambda: self.close())

        def disconnected(self):
            return False


    class LineClient(TCP_Client):
        """Test client using line-based protocol"""

        def __init__(self, server):
            self.msg_count = 0
            super().__init__(server, name="LineClient", connection_timeout=0.5)

        def connected(self):
            print("  [CLIENT] Connected (line protocol)")
            self.raw_send(b"LINE1\r\n")

        def reconstruct_msg(self, data):
            """Parse messages delimited by CRLF"""
            messages = []
            while True:
                idx = data.find(b"\r\n")
                if idx == -1:
                    idx = data.find(b"\n")
                if idx == -1:
                    break
                messages.append(data[:idx])
                if data[idx:idx+2] == b"\r\n":
                    data = data[idx+2:]
                else:
                    data = data[idx+1:]
            return messages, data

        def process_msg(self, response):
            self.msg_count += 1
            results.add_client_msg(1, response)
            if self.msg_count == 1:
                self.raw_send(b"LINE2\r\n")

        def disconnected(self):
            return False


    #------------------------------------------------------------------
    # TEST FUNCTIONS
    #------------------------------------------------------------------

    def run_test_1_basic_exchange():
        """Test 1: Basic single client, single message exchange"""
        print("\n" + "="*60)
        print("TEST 1: Basic single message exchange")
        print("="*60)

        results.clear()
        reset_reactor()

        # Create server
        server = TCP_Server(RecordMarkingHandler, (HOST, PORT))
        server.max_messages_per_client = 1

        # Create client with one message
        client = RecordMarkingClient((HOST, PORT), 1, [b"Hello, Server!"])

        # Schedule shutdown
        def shutdown():
            print("  [TEST] Shutting down...")
            Reactor.stop()

        Reactor.get().schedule(2, shutdown)

        # Run
        Reactor.run_until_stopped()

        # Verify
        assert len(results.server_received) == 1, f"Expected 1 server message, got {len(results.server_received)}"
        assert len(results.client_received.get(1, [])) == 1, f"Expected 1 client message"
        assert results.server_received[0][0] == b"Hello, Server!"
        assert results.client_received[1][0] == b"ECHO:Hello, Server!"

        print("TEST 1: PASSED ✓")
        return True


    def run_test_2_ping_pong():
        """Test 2: Multiple message ping-pong"""
        print("\n" + "="*60)
        print("TEST 2: Multiple message ping-pong (3 rounds)")
        print("="*60)

        results.clear()
        reset_reactor()

        # Create server
        server = TCP_Server(RecordMarkingHandler, (HOST, PORT + 1))
        server.max_messages_per_client = 3

        # Create client with multiple messages
        messages = [
            b"Message 1: Hello",
            b"Message 2: How are you?",
            b"Message 3: Goodbye!",
        ]
        client = RecordMarkingClient((HOST, PORT + 1), 1, messages)

        # Schedule shutdown
        Reactor.get().schedule(3, lambda: Reactor.stop())

        # Run
        Reactor.run_until_stopped()

        # Verify
        assert len(results.server_received) == 3, f"Expected 3 server messages, got {len(results.server_received)}"
        assert len(results.client_received.get(1, [])) == 3, f"Expected 3 client messages"

        for i, msg in enumerate(messages):
            assert results.server_received[i][0] == msg
            assert results.client_received[1][i] == b"ECHO:" + msg

        print("TEST 2: PASSED ✓")
        return True


    def run_test_3_multiple_clients():
        """Test 3: Multiple simultaneous clients"""
        print("\n" + "="*60)
        print("TEST 3: Multiple simultaneous clients (3 clients)")
        print("="*60)

        results.clear()
        reset_reactor()

        # Create server
        server = TCP_Server(RecordMarkingHandler, (HOST, PORT + 2))
        server.max_messages_per_client = 2

        # Create multiple clients
        clients = []
        for i in range(3):
            messages = [
                f"Client {i+1} - Message 1".encode(),
                f"Client {i+1} - Message 2".encode(),
            ]
            client = RecordMarkingClient((HOST, PORT + 2), i + 1, messages)
            clients.append(client)
            time.sleep(0.05)  # Small delay between client connections

        # Schedule shutdown
        Reactor.get().schedule(4, lambda: Reactor.stop())

        # Run
        Reactor.run_until_stopped()

        # Verify - each client should have sent 2 messages
        assert len(results.server_received) == 6, f"Expected 6 server messages, got {len(results.server_received)}"

        for client_id in [1, 2, 3]:
            client_msgs = results.client_received.get(client_id, [])
            assert len(client_msgs) == 2, f"Client {client_id} expected 2 messages, got {len(client_msgs)}"

        print("TEST 3: PASSED ✓")
        return True


    def run_test_4_large_message():
        """Test 4: Large message handling"""
        print("\n" + "="*60)
        print("TEST 4: Large message handling (10KB)")
        print("="*60)

        results.clear()
        reset_reactor()

        # Create server
        server = TCP_Server(RecordMarkingHandler, (HOST, PORT + 3))
        server.max_messages_per_client = 1

        # Create client with large message
        large_msg = b"X" * 10000  # 10KB message
        client = RecordMarkingClient((HOST, PORT + 3), 1, [large_msg])

        # Schedule shutdown
        Reactor.get().schedule(2, lambda: Reactor.stop())

        # Run
        Reactor.run_until_stopped()

        # Verify
        assert len(results.server_received) == 1
        assert len(results.server_received[0][0]) == 10000
        assert results.client_received[1][0] == b"ECHO:" + large_msg

        print("TEST 4: PASSED ✓")
        return True


    def run_test_5_line_protocol():
        """Test 5: Protocol with CRLF delimiter"""
        print("\n" + "="*60)
        print("TEST 5: Line-based protocol (CRLF delimiter)")
        print("="*60)

        results.clear()
        reset_reactor()

        server = TCP_Server(LineHandler, (HOST, PORT + 4))
        client = LineClient((HOST, PORT + 4))

        Reactor.get().schedule(2, lambda: Reactor.stop())
        Reactor.run_until_stopped()

        assert len(results.server_received) == 2
        assert results.server_received[0][0] == b"LINE1"
        assert results.server_received[1][0] == b"LINE2"

        print("TEST 5: PASSED ✓")
        return True


    def run_test_6_record_marking():
        """Test 6: Record-marking for TCP message boundary detection"""
        print("\n" + "="*60)
        print("TEST 6: Record-marking message boundary detection")
        print("="*60)

        # Test 6a: Basic encode/decode
        print("\n  --- Test 6a: Basic encode/decode ---")
        original = b"Hello, World!"
        marked = add_record_marker(original)
        recovered, rest = remove_record_marker(marked)
        print(f"  Original:  {original}")
        print(f"  Marked:    {marked!r} ({len(marked)} bytes)")
        print(f"  Recovered: {recovered}")
        assert recovered == original
        assert rest == b""
        print("  ✓ Basic encode/decode works")

        # Test 6b: Simulating TCP fragmentation (partial message arrival)
        print("\n  --- Test 6b: TCP fragmentation (partial arrivals) ---")
        message = b"This is a longer message for fragmentation test"
        marked = add_record_marker(message)

        # Simulate receiving data in chunks (like TCP might deliver)
        chunk1 = marked[:10]   # First 10 bytes
        chunk2 = marked[10:30] # Next 20 bytes
        chunk3 = marked[30:]   # Rest

        buffer = b""
        chunks_received = 0

        # Receive chunk 1 - incomplete
        buffer += chunk1
        result, buffer = remove_record_marker(buffer)
        chunks_received += 1
        print(f"  After chunk {chunks_received} ({len(chunk1)} bytes): result={result}, buffer_len={len(buffer)}")
        assert result is None, "Should not decode incomplete message"

        # Receive chunk 2 - still incomplete
        buffer += chunk2
        result, buffer = remove_record_marker(buffer)
        chunks_received += 1
        print(f"  After chunk {chunks_received} ({len(chunk2)} bytes): result={result}, buffer_len={len(buffer)}")
        assert result is None, "Should not decode incomplete message"

        # Receive chunk 3 - now complete
        buffer += chunk3
        result, buffer = remove_record_marker(buffer)
        chunks_received += 1
        print(f"  After chunk {chunks_received} ({len(chunk3)} bytes): result={result!r}")
        assert result == message, f"Expected {message}, got {result}"
        assert buffer == b""
        print("  ✓ TCP fragmentation handling works")

        # Test 6c: Simulating TCP coalescing (multiple messages in one packet)
        print("\n  --- Test 6c: TCP coalescing (multiple messages in one packet) ---")
        msg1 = b"First message"
        msg2 = b"Second message"
        msg3 = b"Third message"

        # All three messages arrive in one TCP packet
        coalesced = add_record_marker(msg1) + add_record_marker(msg2) + add_record_marker(msg3)
        print(f"  Coalesced packet: {len(coalesced)} bytes containing 3 messages")

        # Parse all messages from the buffer
        buffer = coalesced
        messages = []
        while buffer:
            result, buffer = remove_record_marker(buffer)
            if result is None:
                break
            messages.append(result)
            print(f"  Extracted message {len(messages)}: {result}")

        assert len(messages) == 3
        assert messages[0] == msg1
        assert messages[1] == msg2
        assert messages[2] == msg3
        print("  ✓ TCP coalescing handling works")

        # Test 6d: Mixed scenario - partial + complete + partial
        print("\n  --- Test 6d: Mixed scenario (realistic TCP behavior) ---")
        msg_a = b"Message A"
        msg_b = b"Message B is a bit longer"
        msg_c = b"Message C"

        marked_a = add_record_marker(msg_a)
        marked_b = add_record_marker(msg_b)
        marked_c = add_record_marker(msg_c)

        # Simulate: half of A, then rest of A + all of B + half of C, then rest of C
        packet1 = marked_a[:6]
        packet2 = marked_a[6:] + marked_b + marked_c[:5]
        packet3 = marked_c[5:]

        buffer = b""
        all_messages = []

        for i, packet in enumerate([packet1, packet2, packet3], 1):
            buffer += packet
            print(f"  Received packet {i}: {len(packet)} bytes, buffer now {len(buffer)} bytes")

            # Extract all complete messages from buffer
            while True:
                result, new_buffer = remove_record_marker(buffer)
                if result is None:
                    break
                all_messages.append(result)
                buffer = new_buffer
                print(f"    -> Extracted: {result}")

        assert len(all_messages) == 3
        assert all_messages[0] == msg_a
        assert all_messages[1] == msg_b
        assert all_messages[2] == msg_c
        print("  ✓ Mixed scenario handling works")

        # Test 6e: Edge cases
        print("\n  --- Test 6e: Edge cases ---")

        # Empty-ish data
        result, rest = remove_record_marker(b"")
        assert result is None
        print("  ✓ Empty data handled")

        # Too short for header
        result, rest = remove_record_marker(b"\x01\x00")
        assert result is None
        print("  ✓ Too-short data handled")

        # String input (should auto-convert)
        marked = add_record_marker("string input")
        result, rest = remove_record_marker(marked)
        assert result == b"string input"
        print("  ✓ String auto-conversion works")

        print("\nTEST 6: PASSED ✓")
        return True


    def run_test_7_simple_demo():
        """Test 7: Simple demo (original test case)"""
        print("\n" + "="*60)
        print("TEST 7: Simple echo demo")
        print("="*60)

        reset_reactor()

        class MyRequestHandler(TCP_RequestHandler):
            """Echo server handler using record-marking."""

            def connected(self):
                print(f"  [SERVER] Client connected from {self.peer_address}")

            def reconstruct_msg(self, data):
                messages = []
                while True:
                    msg, data = remove_record_marker(data)
                    if msg is None:
                        break
                    messages.append(msg)
                return messages, data

            def process_msg(self, msg):
                print(f"  [SERVER] Received: {msg}")
                response = add_record_marker(b"ECHO:" + msg)
                self.raw_send(response)

            def disconnected(self):
                print(f"  [SERVER] Client disconnected")
                return False

        class MyClient(TCP_Client):
            """Test client using record-marking."""

            def __init__(self, server_addr, messages):
                self.messages = messages
                self.msg_index = 0
                self.received_count = 0
                super().__init__(server_addr, name="TestClient", connection_timeout=5)

            def connected(self):
                print("  [CLIENT] Connected to server!")
                self.send_next()

            def send_next(self):
                if self.msg_index < len(self.messages):
                    msg = self.messages[self.msg_index]
                    print(f"  [CLIENT] Sending: {msg}")
                    data = add_record_marker(msg)
                    self.raw_send(data)
                    self.msg_index += 1

            def reconstruct_msg(self, data):
                messages = []
                while True:
                    msg, data = remove_record_marker(data)
                    if msg is None:
                        break
                    messages.append(msg)
                return messages, data

            def process_msg(self, msg):
                print(f"  [CLIENT] Received: {msg}")
                self.received_count += 1
                if self.msg_index < len(self.messages):
                    self.schedule(0.1, lambda: self.send_next())
                elif self.received_count >= len(self.messages):
                    print("  [CLIENT] All messages exchanged, stopping...")
                    self.schedule(0.5, lambda: Reactor.stop())

            def disconnected(self):
                print("  [CLIENT] Disconnected from server")
                return False

        server_addr = ("127.0.0.1", PORT + 6)

        # Create server and client
        server = TCP_Server(MyRequestHandler, server_addr)

        messages = [
            b"Hello, Server!",
            b"How are you today?",
            b"Goodbye!",
        ]
        client = MyClient(server_addr, messages)

        # Safety timeout
        Reactor.get().schedule(10, lambda: Reactor.stop())

        # Run the shared reactor
        Reactor.run_until_stopped()

        print("TEST 7: PASSED ✓")
        return True


    def main():
        print("\n" + "#"*60)
        print("#" + " "*12 + "TCP LAYER TESTS (SchedulableObject)" + " "*10 + "#")
        print("#"*60)

        tests = [
            ("Basic Exchange", run_test_1_basic_exchange),
            ("Ping-Pong", run_test_2_ping_pong),
            ("Multiple Clients", run_test_3_multiple_clients),
            ("Large Message", run_test_4_large_message),
            ("Line Protocol", run_test_5_line_protocol),
            ("Record Marking", run_test_6_record_marking),
            ("Simple Demo", run_test_7_simple_demo),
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
                import traceback
                traceback.print_exc()
                failed += 1

            # Small delay between tests to allow ports to be released
            time.sleep(0.5)

        print("\n" + "="*60)
        print(f"RESULTS: {passed} passed, {failed} failed")
        print("="*60)

        return failed == 0


    import sys
    success = main()
    sys.exit(0 if success else 1)
