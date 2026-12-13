"""Pure Python reference calculations for the discussion and unit tests."""
from math import ceil, floor


def effective_kernel(kernel: int, dilation: int = 1) -> int:
    if kernel < 1 or dilation < 1:
        raise ValueError('Kernel and dilation must be positive')
    return dilation * (kernel - 1) + 1


def conv_output_size(input_size: int, kernel: int = 3, stride: int = 1,
                     padding: str = 'same', dilation: int = 1, pad_per_side: int = 0) -> int:
    if stride < 1:
        raise ValueError('Stride must be positive')
    if padding.lower() == 'same':
        return ceil(input_size / stride)
    if padding.lower() == 'valid':
        return floor((input_size - effective_kernel(kernel, dilation)) / stride) + 1
    if padding.lower() == 'explicit':
        return floor((input_size + 2 * pad_per_side - effective_kernel(kernel, dilation)) / stride) + 1
    raise ValueError(f'Unsupported padding: {padding}')


def conv_parameters(kernel_h: int, kernel_w: int, in_channels: int, out_channels: int) -> int:
    return (kernel_h * kernel_w * in_channels + 1) * out_channels


def dense_parameters(in_units: int, out_units: int) -> int:
    return (in_units + 1) * out_units


def scratch_reference_rows(dilated: bool = False):
    d = 2 if dilated else 1
    return [
        ('Input', '96x96x3', '-', 0),
        ('Conv 16', '96x96x16', '3x3, stride=1, SAME, d=1', conv_parameters(3, 3, 3, 16)),
        ('Pool 1', '48x48x16', '2x2, stride=2', 0),
        ('Conv 32', '48x48x32', f'3x3, stride=1, SAME, d={d}', conv_parameters(3, 3, 16, 32)),
        ('Pool 2', '24x24x32', '2x2, stride=2', 0),
        ('Conv 64', '24x24x64', '3x3, stride=1, SAME, d=1', conv_parameters(3, 3, 32, 64)),
        ('Pool 3', '12x12x64', '2x2, stride=2', 0),
        ('Global Average Pool', '64', '-', 0),
        ('Dense 32', '32', '-', dense_parameters(64, 32)),
        ('Dropout 0.2', '32', '-', 0),
        ('Dense 5 softmax', '5', '-', dense_parameters(32, 5)),
    ]


def scratch_parameter_total():
    return sum(row[3] for row in scratch_reference_rows())
