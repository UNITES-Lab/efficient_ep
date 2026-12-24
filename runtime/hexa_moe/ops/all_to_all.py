import torch

import torch.distributed as dist


class _PostProcessWork:
    """Work wrapper that runs a post-process step after NCCL wait()."""

    def __init__(self, work, postprocess):
        self._work = work
        self._postprocess = postprocess
        self._done = False

    def wait(self):
        if self._work is not None:
            self._work.wait()
        if not self._done:
            self._postprocess()
            self._done = True


def _pack_int16_to_int32(x: torch.Tensor) -> torch.Tensor:
    """Pack pairs of int16 into int32. x last dim must be even."""
    low = (x[..., 0::2].to(torch.int32) & 0xFFFF)
    high = (x[..., 1::2].to(torch.int32) & 0xFFFF) << 16
    return low | high


def _unpack_int32_to_int16(packed: torch.Tensor) -> torch.Tensor:
    """Unpack int32 back to int16 pairs."""
    out = torch.empty(
        packed.shape[:-1] + (packed.shape[-1] * 2,),
        dtype=torch.int16,
        device=packed.device,
    )
    out[..., 0::2] = (packed & 0xFFFF).to(torch.int16)
    out[..., 1::2] = ((packed >> 16) & 0xFFFF).to(torch.int16)
    return out


class AllToAllOp(torch.autograd.Function):

    @staticmethod
    def forward(
            ctx,
            x,
            output_split_sizes,
            input_split_sizes,
            group=None,
            async_op=False
    ):
        ctx.input_shape = x.shape
        ctx.output_split_sizes = output_split_sizes
        ctx.input_split_sizes = input_split_sizes
        ctx.group = group
        ctx.packed = False

        if x.dtype == torch.int16:
            assert x.shape[-1] % 2 == 0, \
                "int16 tensor last dim must be divisible by 2 for pack/unpack"
            ctx.packed = True
            x = _pack_int16_to_int32(x)

        out = torch.empty(
            (sum(output_split_sizes),) + x.shape[1:],
            device=x.device, dtype=x.dtype,
        )
        handle = dist.all_to_all_single(
            out,
            x,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=group,
            async_op=async_op,
        )

        if ctx.packed:
            packed_out = out
            out = torch.empty(
                packed_out.shape[:-1] + (packed_out.shape[-1] * 2,),
                dtype=torch.int16,
                device=packed_out.device,
            )

            def _finalize_unpack():
                out.copy_(_unpack_int32_to_int16(packed_out))

            if async_op:
                handle = _PostProcessWork(handle, _finalize_unpack)
            else:
                _finalize_unpack()

        return out, handle

    @staticmethod
    def backward(
            ctx, 
            grad, 
            _
    ):
        if ctx.needs_input_grad[0]:
            out = torch.empty(
                ctx.input_shape,
                device=grad.device,
                dtype=grad.dtype,
            )
            dist.all_to_all_single(
                out,
                grad,
                output_split_sizes=ctx.input_split_sizes,
                input_split_sizes=ctx.output_split_sizes,
                group=ctx.group,
            )
            return out, None, None, None, None
        return None, None, None, None, None


all_to_all_func = AllToAllOp.apply