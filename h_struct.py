#!/usr/bin/env python3
"""
hstruct - Declarative C-style structure definition for Python

A library for defining and working with binary structures using a clean,
declarative syntax. Supports both big-endian and little-endian structures,
bitfields, nested structures, and arrays.

Example:
    @NStruct  # Big-endian
    class Header:
        magic = Type.uint32
        version = Type.uint16
        flags = Type.Bit16[4]
        reserved = Type.Bit16[12]

    header = Header(magic=0xDEADBEEF, version=1, flags=0xF, reserved=0)
    binary_data = bytes(header)

Author: Hassan El Karouni
"""
__version__ = '0.2'
__author__ = "Hassan El Karouni"

import ctypes
import inspect
import threading
from functools import reduce
from typing import (
    Any, Callable, Dict, List, Optional, Tuple as TypingTuple,
    Type as TypingType, TypeVar, Union
)
import logging

logger = logging.getLogger(__name__)

# Thread-local counter for field ordering
_counter_lock = threading.Lock()
_counter_value = 0

def _next_counter() -> int:
    """Thread-safe counter for maintaining field declaration order."""
    global _counter_value
    with _counter_lock:
        val = _counter_value
        _counter_value += 1
        return val

def reset_counter() -> None:
    """Reset the field counter (useful for testing)."""
    global _counter_value
    with _counter_lock:
        _counter_value = 0

class StructMixin:
    """
    Mixin class providing serialization methods for ctypes structures.
    This class is automatically mixed into structures created with
    @HStruct or @NStruct decorators.
    """

    @classmethod
    def decode(cls, data: bytes, offset: int = 0) -> TypingTuple['StructMixin', bytes]:
        """
        Decode binary data into a structure instance.

        Args:
            data: Binary data to decode
            offset: Byte offset to start reading from

        Returns:
            Tuple of (decoded structure, remaining bytes)

        Raises:
            ValueError: If data is too short for the structure
        """
        instance = cls.from_buffer_copy(data, offset)
        remaining = data[offset + ctypes.sizeof(cls):]
        return instance, remaining

    @classmethod
    def from_bytes(cls, data: bytes, offset: int = 0) -> 'StructMixin':
        """
        Create a structure instance from binary data.

        Args:
            data: Binary data to decode
            offset: Byte offset to start reading from

        Returns:
            Decoded structure instance

        Raises:
            ValueError: If data is too short for the structure
        """
        return cls.from_buffer_copy(data, offset)

    def bytes(self) -> bytes:
        """
        Serialize the structure to bytes.

        Returns:
            Binary representation of the structure
        """
        size = ctypes.sizeof(self)
        buffer = ctypes.create_string_buffer(size)
        ctypes.memmove(ctypes.addressof(buffer), ctypes.addressof(self), size)
        return buffer.raw

    def to_bytes(self) -> bytes:
        """Alias for bytes() method."""
        return self.bytes()

    def __bytes__(self) -> bytes:
        """Support for bytes(struct) syntax."""
        return self.bytes()

    def __len__(self) -> int:
        """Return the size of the structure in bytes."""
        return ctypes.sizeof(self)

    def __eq__(self, other: Any) -> bool:
        """Compare two structures by their binary representation."""
        if not isinstance(other, ctypes.Structure):
            return NotImplemented
        return bytes(self) == bytes(other)

    def __hash__(self) -> int:
        """Hash based on binary representation."""
        return hash(bytes(self))

    def to_dict(self, recursive: bool = True) -> Dict[str, Any]:
        """
        Convert structure to a dictionary.

        Args:
            recursive: If True, nested structures are also converted

        Returns:
            Dictionary representation of the structure
        """
        result = {}
        for field_name, *_ in self._fields_:
            value = getattr(self, field_name)
            if recursive and isinstance(value, ctypes.Structure):
                if hasattr(value, 'to_dict'):
                    value = value.to_dict(recursive=True)
                else:
                    # Handle nested ctypes structures without our mixin
                    value = {f[0]: getattr(value, f[0]) for f in value._fields_}
            elif isinstance(value, ctypes.Array):
                value = list(value)
            result[field_name] = value
        return result

    def hexdump(self, width: int = 16, limit: int = 256) -> str:
        """
        Generate a hex dump of the structure.

        Args:
            width: Number of bytes per line
            limit: Maximum bytes to dump

        Returns:
            Formatted hex dump string
        """
        return hexdump(bytes(self), width=width, limit=limit)

    def __str__(self) -> str:
        """Return hex representation of bytes."""
        return bytes(self).hex()

    def __repr__(self) -> str:
        """Return detailed string representation."""
        lines = [f"{self.__class__.__name__}("]
        for field_name, *_ in self._fields_:
            value = getattr(self, field_name)
            if isinstance(value, ctypes.Structure):
                # Indent nested structure representation
                nested_repr = repr(value)
                nested_lines = nested_repr.split('\n')
                if len(nested_lines) > 1:
                    value_str = nested_lines[0] + '\n' + '\n'.join('    ' + line for line in nested_lines[1:])
                else:
                    value_str = nested_repr
            elif isinstance(value, ctypes.Array):
                if len(value) <= 8:
                    value_str = f"[{', '.join(f'0x{v:02x}' for v in value)}]"
                else:
                    value_str = f"[{', '.join(f'0x{v:02x}' for v in value[:4])}, ... ({len(value)} bytes)]"
            elif isinstance(value, int):
                value_str = f"0x{value:x}" if value > 9 else str(value)
            else:
                value_str = repr(value)
            lines.append(f"    {field_name}={value_str},")
        lines.append(")")
        return '\n'.join(lines)


# Keep old name for backward compatibility
Struct = StructMixin


def _make_struct_decorator(base_type: TypingType[ctypes.Structure]) -> Callable:
    """
    Factory function to create structure decorators.

    Args:
        base_type: ctypes structure base class (BigEndianStructure or LittleEndianStructure)

    Returns:
        Decorator function for creating structures
    """
    def decorator(cls: type) -> type:
        """
        Decorator that transforms a class into a ctypes Structure.

        Fields are defined as class attributes using Type.* notation.
        Field order is preserved based on declaration order.
        """
        # Extract fields (non-dunder attributes)
        fields = [
            (name, value)
            for name, value in cls.__dict__.items()
            if not name.startswith('__')
        ]

        # Sort by the counter value (first element of tuple)
        fields.sort(key=lambda x: x[1][0] if isinstance(x[1], tuple) else 0)

        # Convert to ctypes field format
        ctypes_fields = []
        for name, value in fields:
            if not isinstance(value, tuple):
                continue
            if len(value) == 3:
                # Bitfield: (counter, type, bits)
                ctypes_fields.append((name, value[1], value[2]))
            else:
                # Regular field: (counter, type)
                ctypes_fields.append((name, value[1]))

        # Build new class
        bases = (base_type, StructMixin)
        # Add original bases except object
        for base in cls.__bases__:
            if base is not object and base not in bases:
                bases = bases + (base,)

        class_dict = {
            "_fields_": ctypes_fields,
            "_pack_": 1,  # Pack to 1-byte alignment
            "__doc__": cls.__doc__,
            "__module__": cls.__module__,
        }

        return type(cls.__name__, bases, class_dict)

    return decorator


# Public decorators
HStruct = _make_struct_decorator(ctypes.LittleEndianStructure)
"""Decorator to create a little-endian structure."""

NStruct = _make_struct_decorator(ctypes.BigEndianStructure)
"""Decorator to create a big-endian (network byte order) structure."""


class FieldTuple(tuple):
    """
    Tuple subclass for field definitions supporting array syntax.

    Enables Type.uint8[10] syntax for array fields.
    """

    def __call__(self, args: Union[bytes, bytearray, list]) -> ctypes.Array:
        """
        Create an array instance from data.

        Args:
            args: Data to initialize the array with

        Returns:
            ctypes array instance
        """
        if isinstance(args, bytes):
            args = bytearray(args)
        return self[1](*args)

    def __getitem__(self, key: int) -> 'FieldTuple':
        """
        Create an array type of the given size.

        Args:
            key: Array size, or tuple index (0, 1, 2)

        Returns:
            New FieldTuple with array type, or tuple element
        """
        if key in (0, 1, 2):
            return super().__getitem__(key)
        # Create array type
        return FieldTuple((super().__getitem__(0), super().__getitem__(1) * key))


class BitFieldTuple(tuple):
    """
    Tuple subclass for bitfield definitions.

    Enables Type.Bit16[4] syntax for bitfields.
    """

    def __getitem__(self, bits: int) -> FieldTuple:
        """
        Create a bitfield with the specified number of bits.

        Args:
            bits: Number of bits for the field

        Returns:
            FieldTuple with (counter, type, bits)
        """
        return FieldTuple((
            super().__getitem__(0),
            super().__getitem__(1),
            bits
        ))


def _make_field(ctype: type) -> FieldTuple:
    """Create a field tuple for a ctypes type."""
    return FieldTuple((_next_counter(), ctype))


def _make_bitfield(ctype: type) -> BitFieldTuple:
    """Create a bitfield tuple for a ctypes type."""
    return BitFieldTuple((_next_counter(), ctype, None))


class _TypeFactory:
    """
    Factory for creating field type specifications.

    Provides convenient access to ctypes types with automatic naming:
    - Type.uint8 -> c_uint8
    - Type.uint16 -> c_uint16
    - Type.Bit16[4] -> 4-bit field using uint16 storage
    - Type.uint8[10] -> array of 10 uint8
    - Type.Struct(MyStruct) -> nested structure
    """

    # Cache for resolved types
    _cache: Dict[str, FieldTuple] = {}

    def __getattr__(self, name: str) -> Union[FieldTuple, BitFieldTuple]:
        """
        Get a field type by name.

        Args:
            name: Type name (e.g., 'uint8', 'uint16', 'Bit32')

        Returns:
            Field tuple or bitfield tuple
        """
        # Handle bitfields
        if name.startswith('Bit'):
            bits = name[3:]  # e.g., '16' from 'Bit16'
            ctype = getattr(ctypes, f'c_uint{bits}')
            return _make_bitfield(ctype)

        # Try short name (e.g., 'uint8' -> 'c_uint8')
        try:
            return _make_field(getattr(ctypes, f'c_{name}'))
        except AttributeError:
            pass

        # Try full name (e.g., 'c_uint8')
        try:
            return _make_field(getattr(ctypes, name))
        except AttributeError:
            pass

        # Try global namespace
        if name in globals():
            return _make_field(globals()[name])

        # Try caller's namespace (for custom types defined locally)
        frame = inspect.currentframe()
        try:
            caller_locals = frame.f_back.f_back.f_locals
            if name in caller_locals:
                return _make_field(caller_locals[name])
        finally:
            del frame

        raise AttributeError(f"Unknown type: {name}")

    @staticmethod
    def Struct(struct_type: type) -> FieldTuple:
        """
        Create a nested structure field.

        Args:
            struct_type: The structure class to nest

        Returns:
            Field tuple for the nested structure
        """
        return _make_field(struct_type)


# Singleton instance
Type = _TypeFactory()

def make(base_class: type, data: Optional[bytes] = None) -> Callable:
    """
    Decorator to instantiate a structure with field values.

    Allows defining field values in a declarative style:

        @make(MyStruct)
        class instance:
            field1 = 42
            field2 = 0xFF

    Args:
        base_class: The structure class to instantiate
        data: Optional variable-length data to append

    Returns:
        Decorator function that creates the instance
    """
    def create_instance(cls: type) -> Any:
        """Extract field values from class and create instance."""
        fields = {
            name: value
            for name, value in cls.__dict__.items()
            if not name.startswith('__')
        }
        return base_class(**fields)

    if data is None:
        return lambda cls: create_instance(cls)

    # Create message with variable-length data
    datasize = len(data)

    @NStruct
    class Data:
        data = Type.uint8[datasize]

    @HStruct
    class Message:
        fixed_part = Type.Struct(base_class)
        variable_part = Type.Struct(Data)

    return lambda cls: Message(
        fixed_part=create_instance(cls),
        variable_part=Data(data=Type.uint8[datasize](data))
    )


def method(target_class: type) -> Callable:
    """
    Decorator to add a method to an existing class.

    Example:
        @method(MyStruct)
        def custom_method(self):
            return self.field1 + self.field2

    Args:
        target_class: Class to add the method to

    Returns:
        Decorator that adds the function as a method
    """
    def decorator(func: Callable) -> Callable:
        setattr(target_class, func.__name__, func)
        return func
    return decorator


def checksum(structure: StructMixin) -> int:
    """
    Calculate XOR checksum of all fields in a structure.

    Args:
        structure: Structure to checksum

    Returns:
        XOR of all field values
    """
    return reduce(
        lambda acc, x: acc ^ x,
        (getattr(structure, field[0]) for field in structure._fields_)
    )


def hexdump(data: bytes, width: int = 16, limit: int = 256) -> str:
    """
    Generate a hex dump of binary data.

    Args:
        data: Binary data to dump
        width: Number of bytes per line (default 16)
        limit: Maximum bytes to dump (default 256)

    Returns:
        Formatted hex dump string
    """
    data = data[:limit]
    lines = []
    offset = 0

    while offset < len(data):
        chunk = data[offset:offset + width]

        # Hex portion
        hex_parts = [f"{b:02X}" for b in chunk]
        hex_str = ' '.join(hex_parts)

        # ASCII portion (printable chars only)
        ascii_str = ''.join(
            chr(b) if 32 <= b < 127 else '.'
            for b in chunk
        )

        lines.append(f"{offset:04X}   {hex_str:<{width*3}} {ascii_str}")
        offset += width

    return '\n'.join(lines)


def dump(data: bytes, width: int = 8, limit: int = 80) -> None:
    """
    Print a hex dump of binary data.

    Args:
        data: Binary data to dump (bytes or structure with bytes() method)
        width: Number of bytes per line (default 8)
        limit: Maximum bytes to dump (default 80)
    """
    if hasattr(data, 'bytes'):
        data = data.bytes()
    elif not isinstance(data, (bytes, bytearray)):
        # Handle legacy case where str was passed
        if isinstance(data, str):
            data = data.encode('latin-1')

    print(hexdump(data, width=width, limit=limit))


# Utility function for packing integers
def pack_uint32_be(value: int) -> bytes:
    """Pack a 32-bit unsigned integer as big-endian bytes."""
    import struct
    return struct.pack('!I', value)


# For backward compatibility
tostr4 = pack_uint32_be


def sizeof(struct_or_class: Union[StructMixin, type]) -> int:
    """
    Get the size of a structure in bytes.

    Args:
        struct_or_class: Structure instance or class

    Returns:
        Size in bytes
    """
    return ctypes.sizeof(struct_or_class)


# Backward compatibility aliases
Field = _make_field
BitField = _make_bitfield


################################################################################################
#################################  TESTS ######################################################
################################################################################################

def test():
    """
    Validates all core functionality.
    """
    import binascii
    import array

    @HStruct  # little-endian
    class POINT:
        x = Type.uint32
        y = Type.uint32

    @method(POINT)
    def mymethod(self):
        return 'HELLO WORLD at {0:x} {1:x}'.format(self.x, self.y)

    point = POINT()
    print(repr(point))
    assert point.mymethod() == "HELLO WORLD at 0 0"

    # third way
    @make(POINT)
    class point:
        x = 0x11223344
        y = 0x55667788
    print(point.mymethod())
    dump(point.bytes())

    # with data
    @make(POINT, data=b"IT WORKS")
    class point:
        x = 0x11223344
        y = 0x55667788

    dump(point.bytes())
    assert binascii.hexlify(point.bytes()) == b"4433221188776655495420574f524b53"
    print('Pretty print=', repr(point))

    # Binary representation
    mybinary = point.bytes()
    dump(point.bytes())
    print('rrr', mybinary)
    assert binascii.hexlify(mybinary) == b"4433221188776655495420574f524b53"

    # Decode from binary - returns (object, rest)
    mypoint2, rest = POINT.decode(mybinary)
    assert hex(mypoint2.x), hex(mypoint2.y) == (0x11223344, 0x55667788)
    assert (mypoint2.x, mypoint2.y, rest) == (0x11223344, 0x55667788, b"IT WORKS")

    # Nested structures
    @HStruct
    class RECT:
        upperleft = Type.POINT
        lowerright = Type.POINT

    @method(RECT)
    def hello(self):
        return 'HELLO WORLD', self.upperleft.x

    rc = RECT(POINT(0x11223344, 0x55667788), POINT(3, 7))
    assert (rc.upperleft.x, rc.upperleft.y) == (0x11223344, 0x55667788)
    assert (rc.lowerright.x, rc.lowerright.y) == (3, 7)
    assert rc.hello() == ('HELLO WORLD', 0x11223344)
    assert binascii.hexlify(rc.bytes()) == b"44332211887766550300000007000000"

    # Packing test
    @NStruct
    class X:
        x = Type.uint32
        y = Type.uint8
    assert ctypes.sizeof(X) == 5
    assert ctypes.alignment(X) == 1

    # Bitfields
    @NStruct
    class TAXONOMY:
        kingdom = Type.Bit16[12]
        phylum = Type.Bit16[4]
        phyl1 = Type.Bit8[4]
        phyl2 = Type.Bit8[4]
        phyl3 = Type.Bit8[4]
        phyl4 = Type.Bit8[4]

    assert ctypes.sizeof(TAXONOMY) == (12 + 4 + 4 + 4 + 4 + 4) / 8
    tax = TAXONOMY()
    tax.kingdom = 0xabc
    tax.phylum = 0xd
    tax.phyl1 = 0x3
    tax.phyl2 = 0x1
    tax.phyl3 = 0x2
    tax.phyl4 = 0x3
    assert binascii.hexlify(tax.bytes()) == b"abcd3123"

    # MPEG packet test (complex bitfields + array)
    @NStruct
    class MPEGpacket:
        sync_byte = Type.Bit32[8]
        transport_error_indicator = Type.Bit32[1]
        payload_unit_start_indicator = Type.Bit32[1]
        transport_priority = Type.Bit32[1]
        PID = Type.Bit32[13]
        transport_scrambling_control = Type.Bit32[2]
        adaptation_field_present = Type.Bit32[1]
        payload_present = Type.Bit32[1]
        continuity_counter = Type.Bit32[4]
        data = Type.uint8[184]

    assert ctypes.sizeof(MPEGpacket) == 188, "actual size is %d" % ctypes.sizeof(MPEGpacket)

    def PACKET(payload, pid, **kw):
        return MPEGpacket(
            sync_byte=0x47,
            transport_error_indicator=kw.get("transport_error_indicator", 0),
            payload_unit_start_indicator=kw.get("payload_unit_start_indicator", 0),
            transport_priority=kw.get("transport_priority", 0),
            PID=pid,
            transport_scrambling_control=kw.get("transport_scrambling_control", 0),
            adaptation_field_present=kw.get("adaptation_field_present", 0),
            payload_present=kw.get("payload_present", 1),
            continuity_counter=kw.get("continuity_counter", 0xa),
            data=Type.uint8[184](payload)
        )

    class TSpacket:
        def __init__(self, payload, pid, **kw):
            self.payload = ""
            self.available_pl_space = 184
            self.packet = MPEGpacket(sync_byte=0x47, payload_present=1, PID=pid, **kw)
            self.data = Type.uint8[184](payload)

        def __getattr__(self, name):
            return getattr(self.packet, name)

        def __setattr__(self, name, value):
            if name in ('payload', 'available_pl_space', 'packet'):
                self.__dict__[name] = value
            else:
                setattr(self.packet, name, value)

    # Test various input types
    p = PACKET(array.array('B', [25] * 184), 0x1FFF)
    p = PACKET(array.array('B', b"X" * 184), 0x1FFF)
    p = PACKET(bytes(b"X" * 184), 0x1FFF)
    p = PACKET(bytearray(b"X" * 184), 0x1FFF)
    p = PACKET(b"Y" * 184, 0x1FFF)
    p = TSpacket(b"Y" * 184, 0x1FFF)
    assert p.PID == 0x1fff

    binary = p.bytes()
    assert binascii.hexlify(binary) == bytes("471fff10" + "59" * 184, encoding='ascii')

    # Decode test
    mypacket, rest = MPEGpacket.decode(binary)
    assert rest == b""
    assert mypacket.PID == 0x1FFF
    assert binascii.hexlify(mypacket) == bytes("471fff10" + "59" * 184, encoding='ascii')

    print("Original test() PASSED!")

if __name__ == "__main__":
    test()

if __name__ == "__main__":
    # Additional tests for new features
    import binascii
    print("\n" + "=" * 50)
    print("Testing new features...")

    @NStruct
    class TestHeader:
        magic = Type.uint32
        version = Type.uint16
        flags = Type.uint16

    header = TestHeader(magic=0xDEADBEEF, version=1, flags=0xFF)

    # Test __bytes__ protocol
    assert bytes(header) == header.bytes() == header.to_bytes()
    print("✓ __bytes__ protocol works")

    # Test __len__
    assert len(header) == 8
    print("✓ __len__ works")

    # Test __eq__
    header2 = TestHeader(magic=0xDEADBEEF, version=1, flags=0xFF)
    assert header == header2
    print("✓ __eq__ works")

    # Test to_dict
    d = header.to_dict()
    assert d == {'magic': 0xDEADBEEF, 'version': 1, 'flags': 0xFF}
    print("✓ to_dict() works")

    # Test from_bytes
    header3 = TestHeader.from_bytes(bytes(header))
    assert header == header3
    print("✓ from_bytes() works")

    # Test hexdump method
    hd = header.hexdump()
    assert 'DE AD BE EF' in hd
    print("✓ hexdump() method works")

    print("\nAll tests passed!")

    ################################# IBB HEADER ################################

    @NStruct
    class Header:
        '''	IBB header	'''
        version = Type.uint8  # version number = 1
        length2 = Type.uint8
        length1 = Type.uint8
        length0 = Type.uint8

    def encapsulate(msg, mydata=None):
        """adds IBB header to a message,
        also adds a data section if specified"""
        if mydata is not None:
            datasize = len(mydata)
            if datasize > 1:
                @NStruct
                class Data:
                    data = Type.uint8[datasize]
                @HStruct
                class Message:
                    header = Type.Struct(Header)
                    message = Type.Struct(msg.__class__)
                    datamsg = Type.Struct(Data)
            else:  # weird case when length of data is 1 !!!
                @HStruct
                class Message:
                    header = Type.Struct(Header)  # THIS IS THE RECORD-MARKING !!!
                    message = Type.Struct(msg.__class__)
                    datamsg = Type.uint8
            size = ctypes.sizeof(Message)
            message = Message(
                header=Header(version=1,
                              length2=(size >> 16) & 0xFF,
                              length1=(size >> 8) & 0xFF,
                              length0=(size) & 0xFF),
                message=msg,
                datamsg=Data(data=(Type.uint8[datasize](mydata))
                             ) if datasize > 1 else ord(mydata)
            )
        else:
            class Message:
                header = Type.Struct(Header)
                message = Type.Struct(msg.__class__)
            Message = HStruct(Message)
            size = ctypes.sizeof(Message)
            message = Message(
                header=Header(version=1,
                              length2=(size >> 16) & 0xFF,
                              length1=(size >> 8) & 0xFF,
                              length0=(size) & 0xFF),
                message=msg,
            )
        # print `message`
        return message

    def make_tc(base_klass, data=None):
        """a decorator to instantiate(and encapsulate) a class in a user-friendly way
        adds header to a message
        """
        def make_instance(cls):
            fields = dict(
                [(kee, val) for kee, val in cls.__dict__.items() if not kee.startswith('__')])
            print(f"{base_klass=}{fields=}")
            return base_klass(**fields)
        return lambda k: encapsulate(make_instance(k), data)

    ###################################################################
    #                       IBB TELECOMMAND
    ###################################################################
    @NStruct
    class SatelliteTelecommandMessage:
        request_code = Type.uint16  # value is 4
        command_tag = Type.uint16  # value is ibb_token
        length = Type.uint16  # in bits (minus one !!!!)
        service_vcid = Type.uint8  # Service+ vcid
        map_id = Type.uint8
        priority = Type.uint16
        # TELECOMMAND DATA FOLLOWS HERE
    @NStruct
    class TcAcknowledgementMessage:
        response_id = Type.uint16  # 1 for primary response
        request_code = Type.uint16  # same as corresponding request
        # usually, same as command tag of corresp. request
        command_tag = Type.uint16
        # timetag field, time at which the first bit of the TC message
        # was modulated or the TC request ignored.
        seconds = Type.uint64
        nanoseconds = Type.uint64
        clcw = Type.uint32
        uplink_status = Type.uint32
        ack_status = Type.uint16
        # sent data follows
    ########################### CLCW MESSAGE #################################
    @NStruct
    class CLCWmessage:
        byte1 = Type.uint8
        vcid = Type.Bit8[6]
        spare1 = Type.Bit8[2]
        no_rf = Type.Bit8[1]
        no_bitlock = Type.Bit8[1]
        lockout = Type.Bit8[1]
        wait = Type.Bit8[1]
        retransmit = Type.Bit8[1]
        farmb_counter = Type.Bit8[2]
        spare2 = Type.Bit8[1]
        report_value = Type.uint8
    ########################### COP STATUS #################################
    @NStruct
    class COP_StatusMessage:
        service_type = Type.uint8  # value is 0
        window_size = Type.uint8
        clcw = Type.Struct(CLCWmessage)
    ########################### TC STATUS #################################
    @NStruct
    class TC_StatusMessage:
        service_type = Type.uint8  # value is 1
        packet_type = Type.uint8  # NOT USED
        apid = Type.uint16
        packet_sequence_count = Type.uint16
        status = Type.uint8  # 0 successful, 1 unsuccessful
        request_id = Type.uint16  # ibb_token
    ################################## UNIT TESTS ############################

    def test_header_length():
        assert ctypes.sizeof(Header) == 4

    test_header_length()

    def test_ibb_telecommand():
        my_data = "AABBCCDD".encode()
        assert ctypes.sizeof(SatelliteTelecommandMessage) == 10
        EXPECTED_LENGTH = ctypes.sizeof(Header) + ctypes.sizeof(SatelliteTelecommandMessage) + len(my_data)
        # print EXPECTED_LENGTH
        @make_tc(SatelliteTelecommandMessage, data=my_data)
        class mytc:
            request_code = 4
            command_tag = 0x2222
            length = len(my_data) * 8 - 1
            service_vcid = 0b10000000 + 7  # Service+ vcid
            map_id = 0xAC
            priority = 0xDDEE
        print(repr(mytc))
        # print ctypes.sizeof(mytc), EXPECTED_LENGTH
        assert ctypes.sizeof(mytc) == EXPECTED_LENGTH
        dump(mytc.bytes())
        assert binascii.hexlify(mytc) == b"0100001600042222003f87acddee4141424243434444"

    test_ibb_telecommand()

    def test_ibb_telecommand_ONE_BYTE_PAYLOAD():
        my_data = "A"
        assert ctypes.sizeof(SatelliteTelecommandMessage) == 10
        EXPECTED_LENGTH = ctypes.sizeof(
            Header) + ctypes.sizeof(SatelliteTelecommandMessage) + len(my_data)
        # print EXPECTED_LENGTH
        @make_tc(SatelliteTelecommandMessage, data=my_data)
        class mytc:
            request_code = 4
            command_tag = 0x2222
            length = len(my_data) * 8 - 1
            service_vcid = 0b10000000 + 7  # Service+ vcid
            map_id = 0xAC
            priority = 0xDDEE
        print(repr(mytc))
        # print ctypes.sizeof(mytc), EXPECTED_LENGTH
        assert ctypes.sizeof(mytc) == EXPECTED_LENGTH
        dump(bytes(mytc))
        print(binascii.hexlify(mytc))
        assert binascii.hexlify(mytc) == b"0100000f00042222000787acddee41"

    test_ibb_telecommand_ONE_BYTE_PAYLOAD()

    def test_telecommand_ack():
        assert ctypes.sizeof(TcAcknowledgementMessage) == 32
        @make_tc(TcAcknowledgementMessage)
        class ack:
            response_id = 1  # 1 for primary response
            request_code = 4
            command_tag = 0x7878  # same as above command tag
            seconds = 0x0011223344556677  # time.time()
            nanoseconds = 0x8899aabbccddeeff
            clcw = 0xcccccccc
            uplink_status = 0xdddddddd
            ack_status = 0xeeee
        DEBUG = 1
        if DEBUG:
            dump(bytes(ack))
            dump(ack.bytes())
        assert binascii.hexlify(ack) == b"0100002400010004787800112233445566778899aabbccddeeffccccccccddddddddeeee"

    test_telecommand_ack()

    def testCOP_StatusMessage():
        assert (mlen:=ctypes.sizeof(COP_StatusMessage)) == 6, mlen
        # Build CLCWmessage to produce bytes: 00 00 fa ea
        # 0xfa = 11111010 -> no_rf=1, no_bitlock=1, lockout=1, wait=1, retransmit=1, farmb_counter=01, spare2=0
        my_clcw = CLCWmessage(
            byte1=0x00,
            vcid=0, spare1=0,
            no_rf=1, no_bitlock=1, lockout=1, wait=1, retransmit=1,
            farmb_counter=1, spare2=0,
            report_value=0xea
        )
        @make_tc(COP_StatusMessage)
        class cop:
            service_type = 0  # value is 0
            window_size = 8
            clcw = my_clcw
        DEBUG = 1
        if DEBUG:
            dump(cop.bytes())
        assert binascii.hexlify(cop.bytes()) == b"0100000a00080000faea"

    testCOP_StatusMessage()

    def test_CLCW():
        assert ctypes.sizeof(CLCWmessage) == 4
        @make(CLCWmessage)
        class clcw:
            byte1 = 0xAA
            vcid = 0b111111
            no_rf = 1
            no_bitlock = 1
            lockout = 1
            wait = 1
            retransmit = 0
            farmb_counter = 0b00
            report_value = 0xee
        # dump(bytes(clcw))
        assert len(clcw.bytes()) == 4
        import struct
        a, = struct.unpack("!I", clcw.bytes())
        assert binascii.hexlify(clcw.bytes()) == b"aafcf0ee"

    test_CLCW()
    print("ALL TESTS SUCCESSFUL")
