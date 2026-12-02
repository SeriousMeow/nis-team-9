class PipelineError(Exception):
    pass


class ConfigurationError(PipelineError):
    pass


class UnsupportedFeatureError(PipelineError):
    def __init__(
        self,
        feature: str,
        details: str | None = None,
        hint: str | None = None,
    ) -> None:
        self.feature = feature
        self.details = details
        self.hint = hint
        message = feature
        if details:
            message += f": {details}"
        if hint:
            message += f" ({hint})"
        super().__init__(message)


class UnexpectedSuccessError(PipelineError):
    pass
