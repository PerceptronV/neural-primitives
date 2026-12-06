"""Lossless frozen Huffman transport for fixed-length hard NLI programmes.

Fit on training outputs only. `token` encodes individual symbols; `program`
encodes complete programmes. An escape code plus fixed-width original IDs makes
both codecs total over the declared alphabet, including unseen programmes.
This format assumes all slots are active; it does not encode soft values/masks.
"""
from __future__ import annotations

import hashlib
import heapq
import json
import numbers
import struct
import zlib
from collections import Counter

_HEADER = struct.Struct('>4s32sQQ')  # magic, codec identity, rows, payload bits
_CRC = struct.Struct('>I')
_MAGIC = b'NHC1'


class HuffmanCodec:
    def __init__(self, alphabet_size, slots, mode, entries):
        if mode not in {'token', 'program'} or alphabet_size < 2 or slots < 1:
            raise ValueError('Invalid hard-programme codec configuration')
        self.alphabet_size = alphabet_size
        self.slots = slots
        self.mode = mode
        self.raw_width = (alphabet_size - 1).bit_length()
        self.unit_size = 1 if mode == 'token' else slots
        self.entries = tuple((None if u is None else tuple(u), n) for u, n in entries)
        if len({u for u, _ in self.entries}) != len(self.entries):
            raise ValueError('Duplicate codebook entries')
        if not any(u is None for u, _ in self.entries):
            raise ValueError('Missing escape code')
        for unit, length in self.entries:
            if type(length) is not int or not 1 <= length <= 64:
                raise ValueError('Invalid Huffman length')
            if unit is not None and (
                len(unit) != self.unit_size
                or any(type(v) is not int or not 0 <= v < alphabet_size for v in unit)
            ):
                raise ValueError('Invalid codebook symbols')
        # Canonical ordering gives a portable codebook independent of tree objects.
        ordered = sorted(self.entries, key=lambda e: (e[1], e[0] is not None, e[0] or ()))
        self.codes = {}
        self.reverse = {}
        code, previous = 0, 0
        for unit, length in ordered:
            code <<= length - previous
            if code >= 1 << length:
                raise ValueError('Code lengths violate prefix-freeness')
            self.codes[unit] = (code, length)
            self.reverse[length, code] = unit
            code += 1
            previous = length
        self.max_length = max(n for _, n in self.entries)
        self.identity = hashlib.sha256(self.dumps()).digest()

    def dumps(self):
        data = {'format': 'nli-huffman-codec-v1', 'alphabet_size': self.alphabet_size,
                'slots': self.slots, 'mode': self.mode,
                'entries': sorted(self.entries, key=lambda e: (e[0] is not None, e[0] or ()))}
        return json.dumps(data, separators=(',', ':'), sort_keys=True).encode()

    @classmethod
    def loads(cls, data):
        d = json.loads(data)
        if d.get('format') != 'nli-huffman-codec-v1':
            raise ValueError('Unknown codec format')
        return cls(d['alphabet_size'], d['slots'], d['mode'], d['entries'])

    def _rows(self, programs):
        rows = []
        for row in programs:
            row = tuple(row)
            if len(row) != self.slots or any(
                not isinstance(v, numbers.Integral) or isinstance(v, bool)
                or not 0 <= v < self.alphabet_size for v in row
            ):
                raise ValueError('Expected fixed-length hard programmes with valid integer IDs')
            rows.append(tuple(map(int, row)))
        return rows

    def _units(self, rows):
        for row in rows:
            if self.mode == 'program':
                yield row
            else:
                yield from ((v,) for v in row)

    @classmethod
    def fit(cls, programs, *, alphabet_size=512, slots=4, mode='token'):
        validator = cls(alphabet_size, slots, mode, [(None, 1)])
        rows = validator._rows(programs)
        if not rows:
            raise ValueError('Cannot fit an empty corpus')
        counts = Counter(validator._units(rows))
        counts[None] = 1  # fixed escape pseudocount, never estimated on held-out data
        ordered = sorted(counts, key=lambda u: (u is not None, u or ()))
        heap = [(counts[u], i, {u: 0}) for i, u in enumerate(ordered)]
        heapq.heapify(heap)
        serial = len(heap)
        while len(heap) > 1:
            wa, _, a = heapq.heappop(heap)
            wb, _, b = heapq.heappop(heap)
            merged = {u: n + 1 for u, n in (a | b).items()}
            heapq.heappush(heap, (wa + wb, serial, merged))
            serial += 1
        return cls(alphabet_size, slots, mode, list(heap[0][2].items()))

    def encode(self, programs):
        rows = self._rows(programs)
        payload = bytearray()
        accumulator, pending, bit_count = 0, 0, 0

        def put(value, length):
            nonlocal accumulator, pending, bit_count
            accumulator = (accumulator << length) | value
            pending += length
            bit_count += length
            while pending >= 8:
                pending -= 8
                payload.append((accumulator >> pending) & 255)
                accumulator &= (1 << pending) - 1

        for unit in self._units(rows):
            known = unit in self.codes
            put(*self.codes[unit if known else None])
            if not known:
                for v in unit:
                    put(v, self.raw_width)
        if pending:
            payload.append(accumulator << (8 - pending))
        packet = _HEADER.pack(_MAGIC, self.identity, len(rows), bit_count) + payload
        return packet + _CRC.pack(zlib.crc32(packet))

    def _unpack(self, packet):
        if len(packet) < _HEADER.size + _CRC.size:
            raise ValueError('Truncated packet')
        if zlib.crc32(packet[:-4]) != _CRC.unpack(packet[-4:])[0]:
            raise ValueError('Packet checksum mismatch')
        magic, identity, rows, bits = _HEADER.unpack(packet[:_HEADER.size])
        if magic != _MAGIC or identity != self.identity:
            raise ValueError('Wrong codec or packet version')
        payload = packet[_HEADER.size:-4]
        units = rows * (self.slots if self.mode == 'token' else 1)
        if len(payload) != (bits + 7) // 8 or bits < units:
            raise ValueError('Invalid payload shape')
        if bits % 8 and payload[-1] & ((1 << (8 - bits % 8)) - 1):
            raise ValueError('Nonzero padding')
        return rows, bits, payload

    def statistics(self, packet):
        rows, bits, payload = self._unpack(packet)
        return {'programmes': rows, 'payload_bits': bits, 'payload_bytes': len(payload),
                'framing_bytes': _HEADER.size + _CRC.size, 'packet_bytes': len(packet),
                'bits_per_programme_payload': bits / rows if rows else 0,
                'bits_per_programme_packet': len(packet) * 8 / rows if rows else 0}

    def decode(self, packet):
        rows, bit_count, payload = self._unpack(packet)
        position = 0

        def take(length):
            nonlocal position
            if position + length > bit_count:
                raise ValueError('Truncated codeword or escape')
            value = 0
            for _ in range(length):
                value = (value << 1) | ((payload[position // 8] >> (7 - position % 8)) & 1)
                position += 1
            return value

        decoded = []
        units = rows * (self.slots if self.mode == 'token' else 1)
        for _ in range(units):
            code = 0
            for length in range(1, self.max_length + 1):
                code = (code << 1) | take(1)
                if (length, code) in self.reverse:
                    unit = self.reverse[length, code]
                    break
            else:
                raise ValueError('Invalid Huffman prefix')
            if unit is None:
                unit = tuple(take(self.raw_width) for _ in range(self.unit_size))
                if any(v >= self.alphabet_size for v in unit):
                    raise ValueError('Escaped symbol outside alphabet')
            decoded.extend(unit)
        if position != bit_count:
            raise ValueError('Trailing undecoded bits')
        return [tuple(decoded[i:i + self.slots]) for i in range(0, len(decoded), self.slots)]
