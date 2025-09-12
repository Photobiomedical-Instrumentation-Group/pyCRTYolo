import tomllib  # Python ≥3.11
import tomli_w
import logging
import logging.config
from pathlib import Path

configDict = {
    "version": 1,
    "disable_existing_loggers": True,
    "formatters": {
        "simple": {"format": "[%(levelname)s] %(message)s"},
        "detailed": {
            "format": "[%(asctime)s] [%(levelname)s] %(message)s",
            "datefmt": "%Y-%m-%dT%H:%M:%S%z",
        },
    },
    "handlers": {
        "stdout": {
            "class": "logging.StreamHandler",
            "level": "DEBUG",
            "formatter": "simple",
            "stream": "ext://sys.stderr",
        },
        "file": {
            "class": "logging.handlers.RotatingFileHandler",
            "level": "DEBUG",
            "formatter": "detailed",
            "filename": "test.log",
            "maxBytes": 10_000_000,
            "backupCount": 3,
        },
    },
    "loggers": {
        "fileAndStdout": {
            "level": "INFO",
            "handlers": ["stdout", "file"],
        },
        "fileOnly": {
            "level": "INFO",
            "handlers": ["file"],
        },
        "stdoutOnly": {
            "level": "INFO",
            "handlers": ["stdout"],
        },
        "debug": {
            "level": "DEBUG",
            "handlers": ["stdout"],
        },
    },
}


def saveDictToToml(data, filepath):
    with open(filepath, "wb") as f:
        tomli_w.dump(data, f)


def loadTomlToDict(filepath):
    with open(filepath, "rb") as f:
        return tomllib.load(f)


def loadLoggingConfig(configPath, logPath="log.log"):
    configDict = loadTomlToDict(configPath)
    logPath = Path(logPath)
    logPath.parent.mkdir(parents=True, exist_ok=True)
    configDict["handlers"]["file"]["filename"] = logPath
    return configDict


def setupLogger(
    configPath,
    logPath="log.log",
    loggerName="stdoutOnly",
    logLevel=None,
):
    loadedConfig = loadLoggingConfig(configPath, logPath)
    if logLevel is not None:
        loadedConfig["loggers"][loggerName]["level"] = logLevel
    loadedConfig["loggers"]["root"] = loadedConfig["loggers"][loggerName].copy()
    logging.config.dictConfig(loadedConfig)
    logger = logging.getLogger("root")
    return logger


if __name__ == "__main__":

    saveDictToToml(configDict, "loggingConfig.toml")

    logger = setupLogger(
        "loggingConfig.toml", "test2.log", "fileAndStdout", "DEBUG"
    )
    logger.debug("debug message")
    logger.info("info message")
    logger.warning("warning message")
    logger.error("error message")
    logger.critical("critical message")

    try:
        1 / 0
    except ZeroDivisionError:
        logger.exception("exception message")
