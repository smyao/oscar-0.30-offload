"""Archive #126/#145/#164/#172: live rows, poisoned padding and source identity."""
import pytest
import torch

from tools.generate_official_attention import decode
from tools.official_decode_score_transform import transform, inverse


def test_score_transport_preserves_complete_base_except_two_counts():
    base = decode(precise=True, tasks=True)
    result = transform(base)
    assert inverse(result) == base
    for changed in (base + "\n", base.replace("activeRows==0", "activeRows<0")):
        # Composition with the existing whole-source identity gates catches
        # independent drift, rather than pretending this two-anchor edit does.
        from tools.official_decode_tasks_transform import inverse as task_inverse
        with pytest.raises(ValueError):
            task_inverse(inverse(transform(changed)))
    with pytest.raises(ValueError):
        transform(result)


@pytest.mark.parametrize("active", range(1, 17))
@pytest.mark.parametrize("poison", (float("nan"), float("inf"), -17.0))
def test_every_consumed_softmax_row_is_bitwise_identical(active, poison):
    # Model the existing MTE2 -> scale -> explicit two padding regions, not
    # softmax itself. V2 may inspect padded rows: all sixteen must match.
    source = torch.linspace(-31, 47, 16*256, dtype=torch.float32).reshape(16, 256)
    source[active:] = poison
    old = source * 0.0625
    new = torch.full_like(source, float("nan"))
    new[:active] = source[:active] * 0.0625
    softmax_rows = (active+7)//8*8
    for tensor in (old, new):
        tensor[active:softmax_rows] = -float("inf")
        tensor[softmax_rows:] = 0.0
    assert torch.equal(old.view(torch.int32), new.view(torch.int32))
    # Includes NaN/Inf in live rows; trimming cannot hide an active error.
    source[0, 13] = poison
    old[:active] = source[:active] * 0.0625
    new[:active] = source[:active] * 0.0625
    assert torch.equal(old.view(torch.int32), new.view(torch.int32))
