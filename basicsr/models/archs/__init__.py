# ------------------------------------------------------------------------
# Modified from NAFNet (https://github.com/megvii-research/NAFNet)
# ------------------------------------------------------------------------
import importlib
from os import path as osp
import sys
from basicsr.utils import scandir
from basicsr.models.archs.arch_util import MODEL_REGISTRY, build_model_registry

# automatically scan and import arch modules
# include both original ``*_arch.py`` plug-ins and the ``G*.py`` model files
arch_folder = osp.dirname(osp.abspath(__file__))
# Original BasicSR plug-ins end with ``_arch.py``. The models in this checkout
# are named ``G*-*.py``, so include them explicitly; otherwise ``define_network``
# can never see classes such as ``G1_1``.
arch_filenames = [
    osp.splitext(osp.basename(v))[0] for v in scandir(arch_folder)
    if v.endswith('_arch.py') or (v.startswith('G') and v.endswith('.py'))
]
# import all the arch modules
_arch_modules = [
    importlib.import_module(f'basicsr.models.archs.{file_name}')
    for file_name in arch_filenames
]

# Register all G*-style model classes in one place. Arch files are plain
# modules now and no longer need a ``@register_model`` decorator.
build_model_registry(_arch_modules)


def dynamic_instantiation(modules, cls_type, opt):
    """Dynamically instantiate class.

    Args:
        modules (list[importlib modules]): List of modules from importlib
            files.
        cls_type (str): Class type.
        opt (dict): Class initialization kwargs.

    Returns:
        class: Instantiated class.
    """

    cls_ = MODEL_REGISTRY.get(cls_type)
    if cls_ is None:
        # Fallback for original BasicSR arch modules that are not BioRestore.
        for module in modules:
            cls_ = getattr(module, cls_type, None)
            if cls_ is not None:
                break
    if cls_ is None:
        raise ValueError(f'{cls_type} is not found.')
    return cls_(**opt)


def define_network(opt):
    network_type = opt.pop('type')
    net = dynamic_instantiation(_arch_modules, network_type, opt)
    return net
