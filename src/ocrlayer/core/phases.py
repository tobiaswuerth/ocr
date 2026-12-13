from enum import StrEnum


class Phase(StrEnum):
    READING = "reading"
    COMPILING = "compiling"
    UNCOMPILED = "uncompiled"
