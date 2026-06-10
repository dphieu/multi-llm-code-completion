try:
    from ..fim_training_data import (
        JsonlTextDataset,
        FIMCollator,
        CausalCollator,
        build_draft_vocab_mapping,
    )
except ImportError:
    # import sys
    # from pathlib import Path

    # eagle_dir = Path(__file__).resolve().parents[1]
    # if str(eagle_dir) not in sys.path:
    #     sys.path.insert(0, str(eagle_dir))

    from fim_training_data import (
        JsonlTextDataset,
        FIMCollator,
        CausalCollator,
        build_draft_vocab_mapping,
    )

__all__ = [
    "JsonlTextDataset",
    "FIMCollator",
    "CausalCollator",
    "build_draft_vocab_mapping",
]
