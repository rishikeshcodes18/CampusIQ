class IdpError(Exception):
    pass


class ConfigError(IdpError):
    pass


class ExtractError(IdpError):
    pass


class OcrError(IdpError):
    pass


class CoursesError(IdpError):
    pass


class ChunkError(IdpError):
    pass


class IndexStoreError(IdpError):
    pass


class RetrievalError(IdpError):
    pass


class EvalError(IdpError):
    pass


class LlmError(IdpError):
    pass


class DatabaseError(IdpError):
    pass


class SeedError(IdpError):
    pass


class AccessDeniedError(IdpError):
    pass


class AuthError(IdpError):
    pass


class StreamCancelledError(IdpError):
    pass


class DocumentConflictError(IdpError):
    pass


class InvalidUploadError(IdpError):
    pass
