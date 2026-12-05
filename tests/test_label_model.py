"""The label model on synthetic votes where the true labels are known."""

import numpy as np

from corpus_prep.placement.label_model import dawid_skene, majority, vote

YES, NO, ABSTAIN = 1, 0, -1


def make_votes(n=4000, seed=0):
    """Four sources with known behaviour over turns of which 30% need a call.

    - ``good`` always votes and is right 90% of the time.
    - ``noisy`` always votes and is right 60% of the time.
    - ``yes_only`` says yes on 60% of positive turns and 5% of negative ones.
    - ``no_only`` says no on 50% of negative turns and 5% of positive ones.
    """
    rng = np.random.default_rng(seed)
    truth = rng.random(n) < 0.3
    good = np.where(rng.random(n) < 0.9, truth, ~truth).astype(int)
    noisy = np.where(rng.random(n) < 0.6, truth, ~truth).astype(int)
    yes_only = np.where(rng.random(n) < np.where(truth, 0.6, 0.05), YES, ABSTAIN)
    no_only = np.where(rng.random(n) < np.where(truth, 0.05, 0.5), NO, ABSTAIN)
    return np.stack([good, noisy, yes_only, no_only], axis=1), truth


def test_beats_majority_vote():
    """Weighting sources by reliability must recover more labels than counting votes."""
    votes, truth = make_votes()
    label, _, _ = dawid_skene(votes, max_iter=200, tol=1e-6)
    ds_accuracy = ((label >= 0.5) == truth).mean()
    majority_accuracy = ((majority(votes) >= 0.5) == truth).mean()
    assert ds_accuracy > majority_accuracy + 0.02
    assert ds_accuracy > 0.9


def test_recovers_source_reliability():
    """The rates estimated without labels must match the rates counted with them."""
    votes, truth = make_votes()
    _, prior, confusion = dawid_skene(votes, max_iter=200, tol=1e-6)
    assert abs(prior - truth.mean()) < 0.03

    def says_yes(source, on):
        return (votes[on, source] == YES).mean()

    for source in range(3):
        # confusion[source, class, answer], answers are abstain, no, yes
        assert abs(confusion[source, 1, 2] - says_yes(source, truth)) < 0.05, source
        assert abs(confusion[source, 0, 2] - says_yes(source, ~truth)) < 0.05, source
    # the reliable source must be told apart from the noisy one
    assert confusion[0, 1, 2] - confusion[0, 0, 2] > 2 * (confusion[1, 1, 2] - confusion[1, 0, 2])


def test_one_sided_source_still_moves_the_label():
    """A source that only says yes or nothing must count when it says yes."""
    votes, _ = make_votes()
    label, _, _ = dawid_skene(votes, max_iter=200, tol=1e-6)
    good_says_no = votes[:, 0] == NO
    with_yes = label[good_says_no & (votes[:, 2] == YES) & (votes[:, 3] == ABSTAIN)].mean()
    without = label[good_says_no & (votes[:, 2] == ABSTAIN) & (votes[:, 3] == ABSTAIN)].mean()
    assert with_yes > without + 0.2


def test_vote_needs_a_yes_and_counts_it_above_a_no():
    votes = np.array(
        [
            [ABSTAIN, ABSTAIN, ABSTAIN, ABSTAIN, ABSTAIN],
            [NO, NO, ABSTAIN, ABSTAIN, ABSTAIN],
            [YES, ABSTAIN, ABSTAIN, ABSTAIN, ABSTAIN],
            [YES, NO, NO, ABSTAIN, ABSTAIN],
            [YES, NO, NO, NO, NO],
        ]
    )
    label = vote(votes, no_weight=0.25)
    assert label[0] == 0.0 and label[1] == 0.0  # no evidence, no call
    assert (label >= 0.5).tolist() == [False, False, True, True, False]
    # a contested yes is a weaker label than an unopposed one
    assert label[3] < label[2]
    # at full weight a no cancels a yes
    assert vote(votes, no_weight=1.0)[3] < 0.5


def test_majority_on_a_turn_nobody_voted_on():
    votes = np.array([[YES, YES], [YES, NO], [NO, ABSTAIN], [ABSTAIN, ABSTAIN]])
    # 3 of the 5 votes cast are yes
    assert majority(votes).tolist() == [1.0, 0.5, 0.0, 0.6]
