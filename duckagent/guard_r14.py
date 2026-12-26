"""Post-study guard for two-color tasks. Requires externally issued, versioned permissions."""
from dataclasses import dataclass
from .semantic_r14 import COLORS

@dataclass(frozen=True)
class Permission:
    revision:int
    routes:tuple=()
    failed:str|None=None

class GoalQueue:
    """Single-threaded. An update revokes pending goals before any model response."""
    def __init__(self):
        self.version=0
        self.pending=()
        self.ready=False
        self.grant=None
        self.consumed=True

    def invalidate(self):
        self.pending=()
        self.grant=None
        self.ready=False
        self.consumed=True
        self.version+=1
        return self.version

    def authorize(self,permission,*,stationary):
        if (type(permission.revision)!=int or permission.revision!=self.version or not self.version
            or self.grant is not None or stationary is not True):
            raise ValueError("stale, duplicate or moving")
        self.grant=permission
        self.ready=True
        self.consumed=False

    def submit(self,revision,intent):
        if type(revision)!=int or revision!=self.version or self.consumed or not self.ready:
            raise ValueError("stale or duplicate decision")
        self.consumed=True
        if intent in ("stop","ask"):
            return intent
        if type(intent)!=str or intent not in self.grant.routes:
            raise ValueError("not authorized")
        route=tuple(intent.split("_"))
        if len(route)>2 or len(set(route))!=len(route) or any(c not in COLORS for c in route):
            raise ValueError("invalid route")
        if self.grant.failed is not None and (self.grant.failed not in COLORS or
                len(route)!=1 or self.grant.failed in route):
            raise ValueError("no retry on fallback")
        self.pending=route
        return "accepted"

    def take(self,revision):
        if type(revision)!=int or revision!=self.version or not self.ready or not self.pending:
            raise ValueError("no authorized goal")
        target,self.pending=self.pending[0],self.pending[1:]
        self.ready=False
        return target

    def finish(self,revision,*,succeeded,settled):
        if (type(revision)!=int or revision!=self.version or self.grant is None or self.ready):
            raise ValueError("unexpected receipt")
        if succeeded is not True or settled is not True:
            self.invalidate()
        else:
            self.ready=True

