"""Combines the votes of all label sources into one label per turn."""

import numpy as np


def vote(votes: np.ndarray, no_weight: float) -> np.ndarray:
    """Return each turn's label as its weighted share of yes votes.

    Every turn starts with one standing no vote, so a turn nobody voted on
    is labelled 0. A yes vote counts 1 and a no vote counts ``no_weight``
    (under 1). A no only says the turn reads like a question or a closing,
    and agents often look something up and then just ask the next question.

    This is the default label model. It needs no fitting.
    """
    yes = (votes == 1).sum(axis=1)
    no = (votes == 0).sum(axis=1)
    return yes / (yes + no_weight * (no + 1))


def majority(votes: np.ndarray) -> np.ndarray:
    """Return the share of yes among the votes cast on each turn.

    A turn nobody voted on gets the overall share of yes votes.
    """
    yes = (votes == 1).sum(axis=1)
    cast = yes + (votes == 0).sum(axis=1)
    overall = yes.sum() / max(cast.sum(), 1)
    return np.where(cast > 0, yes / np.maximum(cast, 1), overall)


def dawid_skene(votes: np.ndarray, max_iter: int, tol: float, smoothing: float = 1.0):
    """Estimate each turn's label and each source's reliability together.

    No ground truth is needed. The method finds, for every source, how often
    it says yes, no or nothing on turns that truly need a call and on turns
    that do not. It weights each vote by that, and repeats until the labels
    stop moving. It starts from the majority vote.

    An abstain counts as a third answer. A source that only ever says yes or
    nothing would otherwise look uninformative, since it never says no.

    Not the default. It needs sources that often vote on the same turns,
    and the placement sources rarely do.

    Parameters
    ----------
    votes : array of shape (turns, sources)
        1 for yes, 0 for no and -1 for abstain.
    max_iter : int
    tol : float
        Stop when no label moves by more than this.
    smoothing : float
        Count added to every cell, which keeps probabilities off zero.

    Returns
    -------
    label : array of shape (turns,)
        Probability that the turn needs a tool call.
    prior : float
        Overall share of turns that need one.
    confusion : array of shape (sources, 2, 3)
        ``confusion[s, y, k]`` is the probability that source ``s`` answers
        ``k`` on a turn of class ``y``, with ``y`` 0 for no call and 1 for a
        call, and ``k`` 0 for abstain, 1 for no and 2 for yes.
    """
    answers = np.eye(3)[votes + 1]  # (turns, sources, 3)
    label = majority(votes)
    for _ in range(max_iter):
        weight = np.stack([1 - label, label], axis=1)  # (turns, 2)
        prior = (weight.sum(axis=0) + smoothing) / (len(votes) + 2 * smoothing)
        confusion = np.einsum("ty,tsk->syk", weight, answers) + smoothing
        confusion /= confusion.sum(axis=2, keepdims=True)

        log_p = np.log(prior) + np.einsum("tsk,syk->ty", answers, np.log(confusion))
        p = np.exp(log_p - log_p.max(axis=1, keepdims=True))
        new_label = p[:, 1] / p.sum(axis=1)
        moved = np.abs(new_label - label).max()
        label = new_label
        if moved < tol:
            break
    return label, float(prior[1]), confusion
