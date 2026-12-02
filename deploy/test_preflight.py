"""CPU regression checks for corrupt or mismatched safetensors shards."""
import json
import struct
import tempfile
import unittest
from pathlib import Path

from preflight import check_shard


class CheckShard(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'model.safetensors'

    def write(self, tensor, payload=b'\0' * 8):
        header = json.dumps({'weight': tensor}).encode()
        self.path.write_bytes(struct.pack('<Q', len(header)) + header + payload)

    def test_valid_bf16_shape_and_offsets(self):
        self.write({'dtype': 'BF16', 'shape': [2, 2], 'data_offsets': [0, 8]})
        self.assertEqual(check_shard(self.path, ['weight'])['indexed_tensor_bytes'], 8)

    def test_truncated_tensor_data_rejected(self):
        self.write({'dtype': 'BF16', 'shape': [2, 2], 'data_offsets': [0, 8]}, b'\0' * 4)
        with self.assertRaisesRegex(ValueError, 'Truncated/out-of-bounds'):
            check_shard(self.path, ['weight'])

    def test_wrong_index_tensor_rejected(self):
        self.write({'dtype': 'BF16', 'shape': [2, 2], 'data_offsets': [0, 8]})
        with self.assertRaisesRegex(ValueError, 'Index tensor missing'):
            check_shard(self.path, ['another_weight'])

    def test_shape_size_mismatch_rejected(self):
        self.write({'dtype': 'BF16', 'shape': [3, 2], 'data_offsets': [0, 8]})
        with self.assertRaisesRegex(ValueError, 'size/shape mismatch'):
            check_shard(self.path, ['weight'])

    def test_invalid_header_length_rejected(self):
        self.path.write_bytes(struct.pack('<Q', 2 ** 40))
        with self.assertRaisesRegex(ValueError, 'header size'):
            check_shard(self.path, ['weight'])


if __name__ == '__main__':
    unittest.main()
