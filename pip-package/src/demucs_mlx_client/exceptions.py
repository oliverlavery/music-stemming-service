class DemucsMLXError(Exception):
    """Base exception for Demucs-MLX client errors."""
    pass


class ServerError(DemucsMLXError):
    """The remote server returned an error (5xx or explicit error response)."""
    pass


class NetworkError(DemucsMLXError):
    """Could not reach the remote server."""
    pass


class ValidationError(DemucsMLXError):
    """Invalid parameters were provided."""
    pass


class JobFailedError(DemucsMLXError):
    """A job was submitted but failed on the server."""
    pass
