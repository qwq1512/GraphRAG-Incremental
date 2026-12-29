from dataclasses import dataclass

@dataclass(frozen=True)
class ModelResult:
    model: str
    prompt: str
    raw_response: str
    text: str | None
    usage: dict
    http_status: int | None
    error: str | None = None
    provider_called: bool = False


def _unique(pairs):
    result={}
    for key,value in pairs:
        if key in result:
            raise ValueError("Repeated JSON key")
        result[key]=value
    return result
