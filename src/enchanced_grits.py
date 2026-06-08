import itertools
import time
from difflib import SequenceMatcher
from typing import Dict

import numpy as np
from fitz import Rect
from rapidfuzz.distance import LCSseq

from src.utils.metrics import compute_fscore, fuzzy_lcs, lcs_similarity


def initialize_DP(sequence1_length, sequence2_length):
    """
    Helper function to initialize dynamic programming data structures.
    """
    # Initialize DP tables
    scores = np.zeros((sequence1_length + 1, sequence2_length + 1))
    pointers = np.zeros((sequence1_length + 1, sequence2_length + 1))

    # Initialize pointers in DP table
    for seq1_idx in range(1, sequence1_length + 1):
        pointers[seq1_idx, 0] = -1

    # Initialize pointers in DP table
    for seq2_idx in range(1, sequence2_length + 1):
        pointers[0, seq2_idx] = 1

    return scores, pointers


def initialize_DP_temp(sequence1_length, sequence2_length):
    """
    Helper function to initialize dynamic programming data structures.
    """
    # Initialize DP tables
    scores = np.zeros((sequence1_length + 1, sequence2_length + 1))
    pointers = np.zeros((sequence1_length + 1, sequence2_length + 1))

    # Initialize pointers in DP table
    for seq2_idx in range(1, sequence2_length + 1):
        pointers[0, seq2_idx] = 1

    return scores, pointers


def traceback(pointers):
    """
    Dynamic programming traceback to determine the aligned indices
    between the two sequences.

    Traceback convention: -1 = up, 1 = left, 0 = diag up-left
    """
    seq1_idx = pointers.shape[0] - 1
    seq2_idx = pointers.shape[1] - 1
    aligned_sequence1_indices = []
    aligned_sequence2_indices = []
    while not (
        seq1_idx == 0 and seq2_idx == 0
    ):  # while the indexes aren´t equal to zero, i.e., the matrix is not fully visited.
        if (
            pointers[seq1_idx, seq2_idx] == -1
        ):  # the max value in the score matrix in this position was taken by a max value in the row above, i.e., this specific value in second squence matches best with a passed one in the first sequence.
            seq1_idx -= 1
        elif (
            pointers[seq1_idx, seq2_idx] == 1
        ):  # same as first if statement above, but switching first and second sequences.
            seq2_idx -= 1
        else:  # if the cell or row whit the best metric has been found.
            seq1_idx -= 1
            seq2_idx -= 1
            aligned_sequence1_indices.append(seq1_idx)
            aligned_sequence2_indices.append(seq2_idx)

    aligned_sequence1_indices = aligned_sequence1_indices[::-1]
    aligned_sequence2_indices = aligned_sequence2_indices[::-1]

    # estas madres (los headers) deben estar en orden si no no jala la metrica. como va iterando sobre las parejas de original
    # y response, va a poner un 0 en la que encuentre que se parezca más. En este sentido, si partimos desde el 0 más la derecha o más abajo, siempre omitirá encontrar los headers que
    # se encuentran en posiciones que estan en renglones mas arroba pero mas a la derecha o más abajo pero que estan mas a la izquierda()

    return aligned_sequence1_indices, aligned_sequence2_indices


def align_1d(sequence1, sequence2, reward_lookup, return_alignment=False):
    """
    Dynamic programming alignment between two sequences,
    with memoized rewards.

    Sequences are represented as indices into the rewards lookup table.

    Traceback convention: -1 = up, 1 = left, 0 = diag up-left
    """
    sequence1_length = len(sequence1)
    sequence2_length = len(sequence2)

    scores, pointers = initialize_DP(sequence1_length, sequence2_length)

    for seq1_idx in range(1, sequence1_length + 1):
        for seq2_idx in range(1, sequence2_length + 1):
            # reward = reward_lookup[sequence1[seq1_idx - 1] + sequence2[seq2_idx - 1]]
            # str_1 = true_cell_grid[sequence1[seq1_idx - 1]]
            # str_2 = pred_cell_grid[sequence2[seq2_idx - 1]]
            # reward = reward_function(str_1, str_2)
            reward = reward_lookup[sequence1[seq1_idx - 1] + sequence2[seq2_idx - 1]]
            # diag_score = scores[seq1_idx - 1, seq2_idx - 1] + reward
            diag_score = reward
            same_row_score = scores[
                seq1_idx, seq2_idx - 1
            ]  # if the response sequence (seq2) had a grater reward in the past iterations or reviews matching the original squence (seq1)
            # skip_seq1_score = scores[seq1_idx - 1, seq2_idx] # if the original sequence (seq1) had a grater reward in the past iterations or reviews matching the response squence (seq2), it accumulates the max value of reward and propagates it down or right the table

            max_score = max(diag_score, same_row_score)
            scores[seq1_idx, seq2_idx] = max_score
            if diag_score == max_score:
                pointers[seq1_idx, seq2_idx] = 0
            else:  # skip_seq2_score == max_score
                pointers[seq1_idx, seq2_idx] = 1

    # score = scores[-1, -1] #gives the max score among the table, the gratest score over the two sequences
    score = scores[:, -1].sum()

    if not return_alignment:
        return score

    # Traceback
    sequence1_indices, sequence2_indices = traceback_temp(pointers)

    return sequence1_indices, sequence2_indices, score


def weighted_align_1d(sequence1, sequence2, reward_lookup, weights=None):

    n = len(sequence1)
    if not weights:
        weights = np.ones(n)

    avg_score = sum(
        weights[i] * reward_lookup[sequence1[i] + sequence2[i]] for i in range(n)
    ) / sum(weights)
    return avg_score


def traceback_temp(pointers, scores, threshold):
    """
    Dynamic programming traceback to determine the aligned indices
    between the two sequences.

    Traceback convention: -1 = up, 1 = left, 0 = diag up-left
    """
    # seq2_idx = pointers.shape[1] - 1
    n = pointers.shape[0]
    m = pointers.shape[1]
    remaining_s1 = list(range(n - 1))
    remaining_s2 = list(range(m - 1))
    s2_pointers = list(reversed(range(m)))

    aligned_sequence1_indices = list(range(n))
    # we create an array of -1 to insert the correspondant columns in pred sequence
    aligned_sequence2_indices = -np.ones((n - 1), dtype=int)

    # we implement the re-trying way to concatenate pairs
    # when thre's still remaining indexes in sequence 1, we re-trie the concatenation but reducing the 
    # threshold.
    c = 0
    while remaining_s1:
        i = remaining_s1[c]
        for j in s2_pointers[:-1]:
            if pointers[i + 1, j] == 0:
                if scores[i + 1, j] >= threshold:
                    aligned_sequence2_indices[i] = j - 1
                    remaining_s2.remove(j - 1)
                    remaining_s1.remove(i)
                    s2_pointers.remove(j)
                else:
                    aligned_sequence2_indices[i] = - 1

                break
        if c >= len(remaining_s1) - 1:
            c = 0
            threshold *= 0.8
        else:
            c += 1

    aligned_sequence1_indices = aligned_sequence1_indices[:-1]
    
    for r in remaining_s1:
        aligned_sequence1_indices.remove(r)

    return (
        aligned_sequence1_indices,
        remaining_s1,
        aligned_sequence2_indices.tolist(),
        remaining_s2,
    )


def align_2d_outer_temp(true_shape, pred_shape, reward_lookup, weighted, penalty = 1):
    """
    Dynamic programming matrix alignment posed as 2D
    sequence-of-sequences alignment:
    Align two outer sequences whose entries are also sequences,
    where the match reward between the inner sequence entries
    is their 1D sequence alignment score.

    Traceback convention: -1 = up, 1 = left, 0 = diag up-left
    """

    _alignment_func = weighted_align_1d if weighted else align_1d

    scores, pointers = initialize_DP_temp(
        true_shape[0], pred_shape[0]
    )  # creates two tables of shape n_rows+1xn_rows+1

    for row_idx in range(1, true_shape[0] + 1):  # iterates over number of true rows
        for col_idx in range(1, pred_shape[0] + 1):  # iterates over number of pred rows

            # reward = align_1d( # returns the max reward (or metric) in the two sequences, i.e. both rows
            #     [(row_idx - 1, tcol) for tcol in range(true_shape[1])], #all true columns for current true row
            #     [(col_idx - 1, prow) for prow in range(pred_shape[1])], # all pred columns for current pred row
            #     reward_lookup, #shape: true_rows x true_cols x pred_rows x pred_cols
            # )
            reward = _alignment_func(
                [
                    (row_idx - 1, tcol) for tcol in range(true_shape[1])
                ],  # all true columns for current true row
                [
                    (col_idx - 1, prow) for prow in range(pred_shape[1])
                ],  # all pred columns for current pred row
                reward_lookup,  # shape: true_rows x true_cols x pred_rows x pred_cols
            )
            diag_score = reward
            same_row_score = scores[row_idx, col_idx - 1]
            # same_col_score = scores[row_idx - 1, col_idx]

            max_score = max(diag_score, same_row_score)
            scores[row_idx, col_idx] = max_score
            if (
                diag_score == max_score
            ):  # no se estan comparando celdas unicamente, si no una base del maximo para filas y columnas anteriores y el meximo actual. Si solo ponemos diag_score = reward entonces los maximos seran los de cada celada unicamente, y los 1,-1, y 0's nos guiaran a la celda que tenga el maximo de todas, no al maximo de esa columna o fila.
                pointers[row_idx, col_idx] = 0
            else:
                pointers[row_idx, col_idx] = 1

    aligned_true_indices, r1, aligned_pred_indices, r2 = traceback_temp(
        pointers,
        scores,
        threshold=0.65*penalty if weighted else 0.85 * min(true_shape[1], pred_shape[1]) * penalty,
    )

    return aligned_true_indices, r1, aligned_pred_indices, r2


def permutate_array(a: np.array, permutation, remaining, axis=0):
    if not permutation:
        return a

    ori_size = len(permutation)
    n_permutation = permutation[:] + remaining

    idx = [slice(None)] * a.ndim
    idx[axis] = n_permutation
    a_ = a[tuple(idx)]

    rango = slice(0, ori_size)
    idx[axis] = rango

    return a_[tuple(idx)]


def ensure_shape(true_cell_grid, pred_cell_grid):
    o_rows = true_cell_grid.shape[0]
    p_rows = pred_cell_grid.shape[0]
    penalty_over_rows, penalty_over_columns = 1, 1
    if p_rows < o_rows:
        diff = o_rows - p_rows
        penalty_over_rows = diff / o_rows
        false_rows = np.array([['']*p_cols]*(diff))
        pred_cell_grid = np.concatenate((pred_cell_grid, false_rows), axis=0)
    o_cols = true_cell_grid.shape[1]
    p_cols = pred_cell_grid.shape[1]
    if p_cols < o_cols:
        diff = o_cols - p_cols
        penalty_over_columns = diff / o_cols
        false_cols = np.array([['']*(diff)]*p_rows)
        pred_cell_grid = np.concatenate((pred_cell_grid, false_cols), axis=1)

    return pred_cell_grid, penalty_over_rows, penalty_over_columns


def create_reward_lookup(true_cell_grid, pred_cell_grid, reward_function):
    pre_computed_rewards = np.zeros(
        (
            true_cell_grid.shape[0],
            true_cell_grid.shape[1],
            pred_cell_grid.shape[0],
            pred_cell_grid.shape[1],
        )
    )
    transpose_rewards = np.zeros(
        (
            true_cell_grid.shape[1],
            true_cell_grid.shape[0],
            pred_cell_grid.shape[1],
            pred_cell_grid.shape[0],
        )
    )
    # nested loop over true_row, true_col, pred_row, true_col
    for trow, tcol, prow, pcol in itertools.product(
        range(true_cell_grid.shape[0]),
        range(true_cell_grid.shape[1]),
        range(pred_cell_grid.shape[0]),
        range(pred_cell_grid.shape[1]),
    ):

        # iterates over each cell of true and each cell of predict
        reward = reward_function(true_cell_grid[trow, tcol], pred_cell_grid[prow, pcol])

        pre_computed_rewards[trow, tcol, prow, pcol] = reward
        transpose_rewards[tcol, trow, pcol, prow] = reward

    return pre_computed_rewards, transpose_rewards


def factored_2dmss_temp(true_cell_grid, pred_cell_grid, reward_function):
    """
    Factored 2D-MSS: Factored two-dimensional most-similar substructures

    This is a polynomial-time heuristic to computing the 2D-MSS of two matrices,
    which is NP hard.

    A substructure of a matrix is a subset of its rows and its columns.

    The most similar substructures of two matrices, A and B, are the substructures
    A' and B', where the sum of the similarity over all corresponding entries
    A'(i, j) and B'(i, j) is greatest.
    """
    print("start")
    start_time = time.time()

    pred_cell_grid, penalty_over_rows, penalty_over_columns = ensure_shape(true_cell_grid, pred_cell_grid)
    pre_computed_rewards, transpose_rewards = create_reward_lookup(
        true_cell_grid, pred_cell_grid, reward_function
    )

    end_time = time.time()
    elapsed_time = end_time - start_time

    print("Elapsed Time =", elapsed_time)

    num_pos = pred_cell_grid.shape[0] * pred_cell_grid.shape[1]
    num_true = true_cell_grid.shape[0] * true_cell_grid.shape[1]

    ## calculate correct aligment con columns
    (
        true_column_nums,
        remaining_true_columns,
        pred_column_nums,
        remaining_pred_columns,
    ) = align_2d_outer_temp(
        true_cell_grid.shape[:2][::-1],
        pred_cell_grid.shape[:2][::-1],
        transpose_rewards,
        weighted=False,
        penalty=penalty_over_columns
    )

    ##order pred_columns
    pred_cell_grid = permutate_array(
        pred_cell_grid, pred_column_nums, remaining_pred_columns, axis=1
    )

    pre_computed_rewards = permutate_array(
        pre_computed_rewards, pred_column_nums, remaining_pred_columns, axis=-1
    )
    # no longer neccesary to pdate transpose rewards (?
    # transpose_rewards = permutate_array(
    #     transpose_rewards, pred_column_nums, remaining_pred_columns, axis=2
    # )

    true_row_nums, remaining_true_rows, pred_row_nums, remaining_pred_rows = (
        align_2d_outer_temp(
            true_cell_grid.shape[:2],
            pred_cell_grid.shape[:2],
            pre_computed_rewards,
            weighted=True,
            penalty=penalty_over_rows
        )
    )

    pred_cell_grid = permutate_array(
        pred_cell_grid, pred_row_nums, remaining_pred_rows, axis=0
    )
    pre_computed_rewards = permutate_array(
        pre_computed_rewards, pred_row_nums, remaining_pred_rows, axis=2
    )

    visualization, accuracy, positive_match_score, total_of_nan = create_visualization(
        true_cell_grid, pred_cell_grid, pre_computed_rewards
    )

    # true_row_nums, pred_row_nums, row_pos_match_score = align_2d_outer( #match the rows obtaining the max value of each of each row and asign it to the correspondent original row
    #     true_cell_grid.shape[:2], pred_cell_grid.shape[:2], pre_computed_rewards
    # )# obtiene la metrica maxima de cada fila, y a partir de esto crea una tabla para encontrar que los indices de fila original y respuesta correspondientes, como se basa en el valor maximo, puede dar pie a mal interpretaciones

    # pos_match_score_upper_bound = min(row_pos_match_score, col_pos_match_score)
    # upper_bound_score, _, _ = compute_fscore(
    #     pos_match_score_upper_bound, num_pos, num_true
    # )

    # positive_match_score = 0
    # for true_row_num, pred_row_num in zip(true_row_nums, pred_row_nums):
    #     for true_column_num, pred_column_num in zip(true_column_nums, pred_column_nums):
    #         positive_match_score += pre_computed_rewards[
    #             (true_row_num, true_column_num, pred_row_num, pred_column_num)
    #         ]

    fscore, precision, recall = compute_fscore(
        positive_match_score, num_true - total_of_nan, num_pos - total_of_nan
    )

    # print(remaining_pred_rows)

    warning_dict = {
        "rows": remaining_pred_rows,
        "columns": remaining_pred_columns,
        "permutation_columns_order": true_column_nums == pred_column_nums,
        "permutation_rows_order": true_row_nums == pred_row_nums,
        "column_permutation": pred_column_nums,
        "row_permutation": pred_row_nums,
    }

    return (
        fscore,
        precision,
        recall,
        accuracy,
        visualization,
        create_warnings(warning_dict),
    )


def create_warnings(warning_dict):
    warnings = []
    if warning_dict["rows"]:
        # print(f"WARNING - remaing rows in predicted table: {warning_dict["rows"]}")
        warnings.append(
            f"WARNING - remaing rows in predicted table: {warning_dict['rows']}"
        )
    if warning_dict["columns"]:
        warnings.append(
            f"WARNING - remaing columns in predicted table: {warning_dict['columns']}"
        )
    if not warning_dict["permutation_columns_order"]:
        warnings.append(
            f"WARNING - columns had to be reordered: {warning_dict['column_permutation']}"
        )
    if not warning_dict["permutation_rows_order"]:
        warnings.append(
            f"WARNING - rows had to be reordered: {warning_dict['row_permutation']}"
        )

    return warnings


def create_visualization(true, pred, reward_lookup):
    n_rows, n_columns = true.shape
    visualization = np.zeros((n_rows, n_columns * 3), dtype=object)
    positive_match_score = 0
    # number of rows that we wont consider
    total_of_nan = 0

    means = [""] * n_columns * 3
    final_mean = 0

    for c in range(n_columns * 3):
        if c % 3 == 0:
            column = true[:, c // 3]
        if c % 3 == 1:
            column = pred[:, c // 3]
        if c % 3 == 2:

            column = reward_lookup[:, c // 3, :, c // 3] * 100
            column = column.diagonal().copy()
            # we don't consider the empty cells for the metric
            mask = (pred[:, (c - 1) // 3] == "") & (true[:, (c - 2) // 3] == "")
            column[mask] = np.nan
            total_of_nan += np.count_nonzero(np.isnan(column))

            positive_match_score += np.nansum(column)
            c_mean = np.nanmean(column)
            means[c] = c_mean
            final_mean += c_mean
        visualization[:, c] = column

    means.append(final_mean / n_columns)

    visualization = np.append(visualization, [[""]] * n_rows, axis=1)
    visualization = np.append(visualization, [means], axis=0)

    return visualization, means[-1], positive_match_score, total_of_nan


def cells_to_grid(cells, key="bbox"):
    """
    Convert from a list of cells to a matrix of grid cell features.
    This matrix representation is the input to GriTS.

    For key, use:
    - 'bbox' for computing GriTS_Loc
    - 'cell_text' for computing GriTS_Con
    """
    if len(cells) == 0:
        return [[]]
    num_rows = max([max(cell["row_nums"]) for cell in cells]) + 1
    num_columns = max([max(cell["column_nums"]) for cell in cells]) + 1
    cell_grid = np.zeros((num_rows, num_columns)).tolist()
    for cell in cells:
        for row_num in cell["row_nums"]:
            for column_num in cell["column_nums"]:
                cell_grid[row_num][column_num] = cell[key]

    return cell_grid


def cells_to_relspan_grid(cells):
    """
    Convert from a list of cells to the matrix of grid cell features
    used for computing GriTS_Top.
    """
    if len(cells) == 0:
        return [[]]
    num_rows = max([max(cell["row_nums"]) for cell in cells]) + 1
    num_columns = max([max(cell["column_nums"]) for cell in cells]) + 1
    cell_grid = np.zeros((num_rows, num_columns)).tolist()
    for cell in cells:
        min_row_num = min(cell["row_nums"])
        min_column_num = min(cell["column_nums"])
        max_row_num = max(cell["row_nums"]) + 1
        max_column_num = max(cell["column_nums"]) + 1
        for row_num in cell["row_nums"]:
            for column_num in cell["column_nums"]:
                cell_grid[row_num][column_num] = [
                    min_column_num - column_num,
                    min_row_num - row_num,
                    max_column_num - column_num,
                    max_row_num - row_num,
                ]

    return cell_grid


def get_spanning_cell_rows_and_columns(spanning_cells, rows, columns):
    """
    Determine which grid cell locations (row-column) each spanning cell
    corresponds to.
    """
    matches_by_spanning_cell = []
    all_matches = set()
    for spanning_cell in spanning_cells:
        row_matches = set()
        column_matches = set()
        for row_num, row in enumerate(rows):
            bbox1 = [
                spanning_cell["bbox"][0],
                row["bbox"][1],
                spanning_cell["bbox"][2],
                row["bbox"][3],
            ]
            bbox2 = Rect(spanning_cell["bbox"]).intersect(bbox1)
            if bbox2.get_area() / Rect(bbox1).get_area() >= 0.5:
                row_matches.add(row_num)
        for column_num, column in enumerate(columns):
            bbox1 = [
                column["bbox"][0],
                spanning_cell["bbox"][1],
                column["bbox"][2],
                spanning_cell["bbox"][3],
            ]
            bbox2 = Rect(spanning_cell["bbox"]).intersect(bbox1)
            if bbox2.get_area() / Rect(bbox1).get_area() >= 0.5:
                column_matches.add(column_num)
        already_taken = False
        this_matches = []
        for row_num in row_matches:
            for column_num in column_matches:
                this_matches.append((row_num, column_num))
                if (row_num, column_num) in all_matches:
                    already_taken = True
        if not already_taken:
            for match in this_matches:
                all_matches.add(match)
            matches_by_spanning_cell.append(this_matches)
            row_nums = [elem[0] for elem in this_matches]
            column_nums = [elem[1] for elem in this_matches]
            row_rect = Rect()
            for row_num in row_nums:
                row_rect.include_rect(rows[row_num]["bbox"])
            column_rect = Rect()
            for column_num in column_nums:
                column_rect.include_rect(columns[column_num]["bbox"])
            spanning_cell["bbox"] = list(row_rect.intersect(column_rect))
        else:
            matches_by_spanning_cell.append([])

    return matches_by_spanning_cell


def output_to_dilatedbbox_grid(bboxes, labels, scores):
    """
    Compute the matrix of grid cell features for GriTS_Loc but using the raw predicted
    and ground truth bounding boxes, not the post-processed boxes.

    In the case of the model used in the PubTables-1M paper, these boxes are
    *dilated*, which means they are larger than the actual ground truth boxes.

    Computing GriTS_Loc with dilated bounding boxes is probably not very useful
    for model comparison but could be useful for understanding the behavior of
    an individual model.
    """
    rows = [{"bbox": bbox} for bbox, label in zip(bboxes, labels) if label == 2]
    columns = [{"bbox": bbox} for bbox, label in zip(bboxes, labels) if label == 1]
    spanning_cells = [
        {"bbox": bbox, "score": 1}
        for bbox, label in zip(bboxes, labels)
        if label in [4, 5]
    ]
    rows.sort(key=lambda x: x["bbox"][1] + x["bbox"][3])
    columns.sort(key=lambda x: x["bbox"][0] + x["bbox"][2])
    spanning_cells.sort(key=lambda x: -x["score"])
    cell_grid = []
    for row_num, row in enumerate(rows):
        column_grid = []
        for column_num, column in enumerate(columns):
            bbox = Rect(row["bbox"]).intersect(column["bbox"])
            column_grid.append(list(bbox))
        cell_grid.append(column_grid)
    matches_by_spanning_cell = get_spanning_cell_rows_and_columns(
        spanning_cells, rows, columns
    )
    for matches, spanning_cell in zip(matches_by_spanning_cell, spanning_cells):
        for match in matches:
            cell_grid[match[0]][match[1]] = spanning_cell["bbox"]

    return cell_grid


def grits_con(true_text_grid, pred_text_grid):
    """
    Compute GriTS_Con given two matrices of cell text strings.
    """
    return factored_2dmss_temp(
        true_text_grid, pred_text_grid, reward_function=fuzzy_lcs
    )
