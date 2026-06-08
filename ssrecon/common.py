"""Small shared utilities with no other natural home."""
import numpy as np


def _vectorize(signature='(m,n)->(i,j)', included=[0]):
    """Decorator factory that makes 2D functions work with higher
    dimensional arrays.

    Wraps ``numpy.vectorize`` so that a function written for a single 2D
    image operates over a stack of images: the dimensions described by
    ``signature`` (by default the trailing ``(m,n)`` of each included
    argument, producing an ``(i,j)`` output) are treated as "the image", and
    ``numpy.vectorize`` broadcasts/iterates over any leading dimensions.
    Arguments whose positions/keywords are not listed in ``included`` are
    passed through unchanged on every call (``excluded`` in
    ``numpy.vectorize`` terms) -- e.g. scalar config flags that shouldn't be
    broadcast over.

    The returned decorator can also be called directly as a one-off
    vectorizer: ``vectorize = _vectorize()`` below pre-applies it with the
    default signature/``included`` so it can decorate a function in one step
    (``@vectorize``) without parentheses.

    Vendored from the `mas` package (``mas/decorators.py``) so this repo
    carries no dependency on it.

    Args:
        signature (str): A ``numpy.vectorize``-style generalized-ufunc
            signature describing the per-call input/output core dimensions,
            e.g. ``'(m,n)->(i,j)'`` for "each call consumes one 2D array and
            produces one 2D array". Can be overridden per-call by passing a
            ``signature=`` keyword to the wrapped function (it is popped
            before the wrapped function runs and used for that call only).
        included (list[int | str]): Positional indices and/or keyword names
            of the arguments that should be broadcast/iterated over by
            ``numpy.vectorize`` (i.e. *not* excluded). All other arguments
            are passed through as-is on every call.

    Returns:
        Callable[[Callable], Callable]: A decorator that wraps a function
        written for single "core" inputs (e.g. one 2D image) into one that
        accepts stacks of such inputs and applies the function elementwise
        over the leading (non-core) dimensions via ``numpy.vectorize``.
    """
    def decorator(func):
        """Wrap ``func`` (operating on single core-shaped inputs) into a
        version that vectorizes over the leading dimensions of its
        ``included`` arguments.

        Args:
            func (Callable): The function to vectorize, written to operate
                on inputs of the core shape described by ``signature``
                (e.g. a single 2D image).

        Returns:
            Callable: ``new_func``, the vectorized wrapper around ``func``.
        """
        def new_func(*args, **kwargs):
            """Vectorized call wrapper around ``func``.

            Determines which argument positions/keywords are excluded from
            broadcasting (everything not in the enclosing ``included``),
            allows a per-call ``signature`` keyword override, and dispatches
            to ``numpy.vectorize(func, excluded=..., signature=...)``.

            Args:
                *args: Positional arguments forwarded to ``func`` (or
                    broadcast over, for those whose index is in ``included``).
                **kwargs: Keyword arguments forwarded to ``func`` (or
                    broadcast over, for those whose key is in ``included``).
                    May include ``signature`` to override the enclosing
                    ``_vectorize`` call's signature for this invocation only
                    (it is consumed here and not forwarded to ``func``).

            Returns:
                numpy.ndarray | tuple[numpy.ndarray, ...]: The stacked
                result(s) of applying ``func`` elementwise over the leading
                dimensions, as returned by ``numpy.vectorize``.
            """
            nonlocal signature

            # exclude everything except included
            excluded = set(range(len(args))).union(set(kwargs.keys()))
            excluded -= set(included)

            # allow signature override
            if 'signature' in kwargs.keys():
                signature = kwargs['signature']
                kwargs.pop('signature')

            return np.vectorize(func, excluded=excluded, signature=signature)(*args, **kwargs)

        return new_func

    return decorator


vectorize = _vectorize()
"""Callable[[Callable], Callable]: ``_vectorize`` pre-applied with its
default ``signature='(m,n)->(i,j)'`` and ``included=[0]``, usable directly as
a parentheses-free decorator (``@vectorize``) for the common case of
vectorizing a single-2D-image-in/2D-image-out function over its first
(positional) argument.
"""
