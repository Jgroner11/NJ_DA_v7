import logging
import warnings

warnings.filterwarnings('ignore')          # DataJoint 2.x native-type and UMAP warnings
logging.getLogger('datajoint').setLevel(logging.ERROR)

from .cli import main

main()
