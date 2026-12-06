from scripts.meta_structure_renaming import audit


def test_actual_decoder_has_within_slot_alphabet_coordinate_symmetry():
    result = audit()
    assert result["passed"] and result["all256_goal_embeddings_match"]
    assert result["full_candidate_logits_match"]
    assert result["all_neural_gradients_match_under_same_coordinate_permutation"]
