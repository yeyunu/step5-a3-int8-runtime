"""NPU collective + cross-node send/receive correctness probe, no model weights."""
import os
from datetime import timedelta

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

rank = int(os.environ['RANK'])
local_rank = int(os.environ['LOCAL_RANK'])
world = int(os.environ['WORLD_SIZE'])
local_world = int(os.environ['LOCAL_WORLD_SIZE'])
torch.npu.set_device(local_rank)
device = torch.device('npu', local_rank)
dist.init_process_group('hccl', timeout=timedelta(seconds=120))
expected = world * (world + 1) / 2
for count in (1, 1024, 262144):
    value = torch.full((count,), rank + 1, dtype=torch.float32, device=device)
    dist.all_reduce(value)
    torch.npu.synchronize()
    assert torch.all(value == expected).item(), (rank, count)
    print(f'rank={rank} AllReduce count={count} PASS', flush=True)
value = torch.full((1,), rank, dtype=torch.float32, device=device)
gathered = [torch.empty_like(value) for _ in range(world)]
dist.all_gather(gathered, value)
assert [x.item() for x in gathered] == list(range(world))
dist.broadcast(value, src=0)
assert value.item() == 0
if rank == 0:
    dist.send(torch.full((1024,), 7, dtype=torch.float32, device=device), dst=local_world)
elif rank == local_world:
    received = torch.empty(1024, dtype=torch.float32, device=device)
    dist.recv(received, src=0)
    assert torch.all(received == 7).item()
dist.barrier()
torch.npu.synchronize()
print(f'rank={rank} ALL PASS', flush=True)
dist.destroy_process_group()
