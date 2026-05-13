import itertools
from difflib import SequenceMatcher
from rapidfuzz.distance import LCSseq

import numpy as np
from fitz import Rect

def compute_fscore(num_true_positives, num_true, num_positives):
    """
    Compute the f-score or f-measure for a collection of predictions.

    Conventions:
    - precision is 1 when there are no predicted instances
    - recall is 1 when there are no true instances
    - fscore is 0 when recall or precision is 0
    """
    if num_positives > 0:
        precision = num_true_positives / num_positives
    else:
        precision = 1
    if num_true > 0:
        recall = num_true_positives / num_true
    else:
        recall = 1

    if precision + recall > 0:
        fscore = 2 * precision * recall / (precision + recall)
    else:
        fscore = 0

    return fscore, precision, recall

def fuzzy_lcs(string1, string2):
    string1 = string1.upper()
    string2 = string2.upper()
    if len(string1) == 0 and len(string2) == 0:
        return 1
    return LCSseq.normalized_similarity(string1, string2)

def lcs_similarity(string1, string2):
    string1 = string1.upper()
    string2 = string2.upper()
    if len(string1) == 0 and len(string2) == 0:
        return 1
    s = SequenceMatcher(None, string1, string2)
    # agglometrates all matching blocks in the string and calculates their distance compared over the original strings
    lcs = "".join(
        [string1[block.a : (block.a + block.size)] for block in s.get_matching_blocks()]
    )
    return 2 * len(lcs) / (len(string1) + len(string2))


def iou(bbox1, bbox2):
    """
    Compute the intersection-over-union of two bounding boxes.
    """
    intersection = Rect(bbox1).intersect(bbox2)
    union = Rect(bbox1).include_rect(bbox2)

    union_area = union.get_area()
    if union_area > 0:
        return intersection.get_area() / union.get_area()

    return 0