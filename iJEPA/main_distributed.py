# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import argparse
import logging
import pprint
import sys
print('\n'.join(sys.path))
import yaml
from src.train import main as app_main

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()

parser = argparse.ArgumentParser()
parser.add_argument(
    '--fname', type=str,
    help='yaml file containing configuration',
    default='configs.yaml')
parser.add_argument(
    '--load-model', action='store_true',
    help='whether to resume from a previous checkpoint')

def main():
    args = parser.parse_args()
    fname = args.fname
    load_model = args.load_model
    
    logger.info(f'Loading config from: {fname}')
    
    # Load script params
    params = None
    with open(fname, 'r') as y_file:
        params = yaml.load(y_file, Loader=yaml.FullLoader)
        logger.info('Loaded parameters:')
        pp = pprint.PrettyPrinter(indent=4)
        pp.pprint(params)
    
    # Set resume flag based on load_model argument
    resume_preempt = load_model
    
    # Run the main training function
    # The init_distributed() function is called inside app_main
    app_main(args=params, resume_preempt=resume_preempt)

if __name__ == '__main__':
    main()
