# Register adapters. Methods that support multiple task types are split one
# file per (method, task) — <m>.py (classification) + <m>_seg.py + <m>_det.py —
# so editing one task's file never changes another task's adapter_code_hash.
from . import adabn as adabn, adacontrast as adacontrast
from . import becotta as becotta, deyo as deyo
from . import dss as dss
from . import gold as gold, note as note, obao as obao
from . import lame as lame, memo as memo, ods as ods, rmt as rmt, rotta as rotta
from . import santa as santa, t3a as t3a, tea as tea
# classification (+ shared base) modules
from . import cotta as cotta, eata as eata, sar as sar, source as source
from . import tent as tent
# segmentation variants
from . import cotta_seg as cotta_seg, eata_seg as eata_seg
from . import sar_seg as sar_seg, source_seg as source_seg, tent_seg as tent_seg
from . import diga_seg as diga_seg, svdp_seg as svdp_seg, vptta_seg as vptta_seg
# detection variants (DETR)
from . import cotta_det as cotta_det, eata_det as eata_det
from . import sar_det as sar_det, source_det as source_det, tent_det as tent_det
from . import actmad_det as actmad_det, meanteacher_det as meanteacher_det
from . import stfar_det as stfar_det, memclr_det as memclr_det
# detection variants (Faster R-CNN — arch="faster_rcnn")
from . import source_rcnn as source_rcnn, tent_rcnn as tent_rcnn
from . import eata_rcnn as eata_rcnn, sar_rcnn as sar_rcnn, cotta_rcnn as cotta_rcnn
from . import actmad_rcnn as actmad_rcnn, meanteacher_rcnn as meanteacher_rcnn
from . import stfar_rcnn as stfar_rcnn, memclr_rcnn as memclr_rcnn
from . import ioufilter_rcnn as ioufilter_rcnn, sgp_rcnn as sgp_rcnn
from .base import TTAMethod

__all__ = ["TTAMethod"]
