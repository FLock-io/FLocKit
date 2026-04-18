"""
flock_sdk.py - Flask-based HTTP server for the FLock federated learning protocol.

Wraps a ``FlockModel`` instance in a lightweight Flask application that
exposes the model's ``train``, ``evaluate``, ``aggregate``, and
``get_model_info`` methods over a single ``POST /call`` endpoint. Parameter
payloads are transmitted as Base64-encoded strings within JSON bodies, and
non-finite evaluation losses are replaced with a configurable fallback so
the coordinator never observes ``NaN`` / ``inf``.

Key Class:
    FlockSDK    - Initialises Flask routes and delegates to a FlockModel.

Dependencies:
    flask           - HTTP server framework.
    numpy           - Used for finite-value checks on evaluation loss.
    flockit_logger  - Centralised project logging.

Usage:
    from flock_sdk import FlockModel, FlockSDK

    model = MyConcreteModel(args)
    sdk = FlockSDK(model, port=5000)
    sdk.run()
"""

from __future__ import annotations

import base64
import binascii
import inspect
import numbers
import time
from functools import wraps
from typing import Any, Callable

import numpy as np
from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException

from flockit_logger import get_logger
from .flock_model import FlockModel
from constants import (
    FALLBACK_LOSS_VALUE,
    PRODUCT_NAME,
    VENDOR,
    get_product_version,
)

logger = get_logger(__name__)

# Valid method names that the /call endpoint will accept.
_VALID_METHODS: tuple[str, ...] = ("train", "evaluate", "aggregate", "get_model_info")


class FlockSDK:
    """
    HTTP server that exposes a :class:`FlockModel` via the FLock protocol.

    The server provides two routes:

    * ``POST /call`` — Dispatches to ``train``, ``evaluate``, ``aggregate``,
      or ``get_model_info`` depending on the ``method`` field in the JSON body.
    * ``GET /`` — Simple health-check endpoint.

    Attributes:
        flask: The underlying Flask application.
        model: The FlockModel instance being served.
        port: TCP port number for the server.
    """

    def __init__(self, model: FlockModel, debug: bool = False, port: int = 5000) -> None:
        """
        Initialise the SDK server.

        Args:
            model: A concrete ``FlockModel`` implementation whose methods will
                be exposed over HTTP.
            debug: Flask debug mode for local development.
            port: Port number on which the Flask server will listen.
        """
        self.flask = Flask(__name__)
        self.model = model
        self.debug = debug
        self.port = port

        logger.info(
            f"{PRODUCT_NAME} v{get_product_version()} | "
            f"FlockSDK initialised: model={type(model).__name__}, "
            f"port={port}, debug={debug}"
        )

        self.flask.add_url_rule(
            "/call",
            endpoint="call",
            view_func=self._with_request_logging(self._handle_call),
            methods=["POST"],
        )
        # Health endpoint stamps the FLocKit brand so external probes
        # (k8s liveness, monitoring, registries) can attribute the running
        # service to a product + vendor + version. The legacy ``service``
        # field is preserved for backward compatibility with existing
        # health-check tooling.
        self.flask.add_url_rule(
            "/",
            endpoint="health",
            view_func=lambda: {
                "status": "running",
                "service": "FLock SDK",
                "product": PRODUCT_NAME,
                "vendor": VENDOR,
                "version": get_product_version(),
            },
            methods=["GET"],
        )
        self.flask.register_error_handler(Exception, self._handle_exception)

    # -------------------------------------------------------------------------
    # Request handling
    # -------------------------------------------------------------------------

    def _with_request_logging(self, func: Callable) -> Callable:
        """
        Decorator that logs metadata for every incoming request before
        dispatching to the actual handler.

        Args:
            func: The view function to wrap.

        Returns:
            Wrapped view function with request-level logging.
        """

        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            method = "unknown"
            try:
                json_data = request.get_json(silent=True)
                has_params = False
                list_count = 0

                if isinstance(json_data, dict):
                    method = json_data.get("method", "unknown")
                    has_params = (
                        "parameters" in json_data
                        and json_data.get("parameters") is not None
                    )
                    params_list = json_data.get("parameters_list")
                    list_count = len(params_list) if isinstance(params_list, list) else 0

                logger.info(
                    f"API call start | method={method} | "
                    f"parameters_present={has_params} | "
                    f"parameters_list_count={list_count} | "
                    f"client_ip={request.remote_addr}"
                )
                response = func(*args, **kwargs)
                duration = time.perf_counter() - start
                logger.info(
                    f"API call finished | method={method} | "
                    f"duration={duration:.3f}s | status=ok"
                )
                return response
            except Exception as exc:
                duration = time.perf_counter() - start
                logger.opt(exception=True).error(
                    f"API call failed | method={method} | "
                    f"duration={duration:.3f}s | error={exc}"
                )
                raise

        return wrapper

    def _handle_exception(self, exc: Exception) -> Any:
        """
        Convert unhandled exceptions into a JSON response.

        Args:
            exc: The raised exception.

        Returns:
            Flask JSON response with appropriate status code.
        """
        status_code = 500
        if isinstance(exc, HTTPException):
            status_code = exc.code or 500
        elif isinstance(exc, ValueError):
            status_code = 400
        elif isinstance(exc, RuntimeError) and "Invalid SDK method" in str(exc):
            status_code = 400

        logger.exception(f"Unhandled SDK error: {exc}")
        client_error = str(exc) if status_code < 500 else "Internal server error"
        return jsonify({"status": "error", "error": client_error}), status_code

    @staticmethod
    def _decode_base64_payload(payload: str, field_name: str) -> bytes:
        """
        Decode a Base64 payload with strict validation.

        Args:
            payload: Base64-encoded ASCII string.
            field_name: Request field name for diagnostics.

        Returns:
            Decoded bytes.

        Raises:
            ValueError: If payload is not a valid Base64 string.
        """
        if not isinstance(payload, str):
            raise ValueError(f"Field '{field_name}' must be a base64 string")
        try:
            return base64.b64decode(payload, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError(f"Invalid base64 content in field '{field_name}'") from exc

    def _handle_call(self) -> Any:
        """
        Main request handler for the ``/call`` endpoint.

        Reads the ``method`` field from the JSON body, decodes any Base64
        parameters, invokes the corresponding model method, and returns the
        result as JSON.

        Returns:
            A Flask JSON response with the operation result.

        Raises:
            RuntimeError: If the requested method is not in ``_VALID_METHODS``.
        """
        method: str = "unknown"
        try:
            data = request.get_json(force=True) or {}
            if not isinstance(data, dict):
                raise ValueError("Request JSON body must be an object")

            method = data.pop("method", None)
            if method is None:
                raise ValueError("Missing required field 'method'")

            # --- Validate method ---
            if method not in _VALID_METHODS:
                logger.error(f"Invalid SDK method attempted: {method}")
                raise RuntimeError(
                    f"Invalid SDK method '{method}'. "
                    f"Valid methods: {list(_VALID_METHODS)}"
                )

            model_func = getattr(self.model, method)

            # --- Decode parameters ---
            if method == "train" and "parameters" not in data:
                logger.warning(
                    "Train method called without 'parameters' field. "
                    "Setting parameters=None."
                )
                data["parameters"] = None

            raw_parameters = data.pop("parameters", None)
            parameters: bytes | None = (
                self._decode_base64_payload(raw_parameters, "parameters")
                if raw_parameters is not None
                else None
            )
            if parameters is not None:
                logger.debug(f"Decoded parameters: {len(parameters)} bytes")

            raw_parameters_list = data.pop("parameters_list", None)
            parameters_list: list[bytes] | None = None
            if raw_parameters_list is not None:
                if not isinstance(raw_parameters_list, list):
                    raise ValueError("Field 'parameters_list' must be a list of base64 strings")
                parameters_list = [
                    self._decode_base64_payload(p, "parameters_list")
                    for p in raw_parameters_list
                ]
            if parameters_list is not None:
                logger.debug(
                    f"Decoded parameters_list: {len(parameters_list)} clients, "
                    f"sizes={[len(p) for p in parameters_list]} bytes"
                )

            # --- Dispatch to the appropriate model method ---
            if method == "train":
                trained = self._invoke_model_method(
                    model_func=model_func,
                    method=method,
                    parameters=parameters,
                    parameters_list=parameters_list,
                    extra_fields=data,
                )
                logger.info(f"Training round completed successfully. Output: {len(trained)} bytes")
                return jsonify(
                    {"parameters": base64.b64encode(trained).decode("ascii")}
                )

            if method == "evaluate":
                loss = self._invoke_model_method(
                    model_func=model_func,
                    method=method,
                    parameters=parameters,
                    parameters_list=parameters_list,
                    extra_fields=data,
                )
                logger.info(f"Evaluation completed. Loss={loss}")

                # Guard against non-finite values
                if isinstance(loss, bool) or not isinstance(loss, numbers.Real):
                    logger.warning(
                        f"Non-numeric loss value detected: {loss}. "
                        f"Using fallback value {FALLBACK_LOSS_VALUE}."
                    )
                    return jsonify({"loss": FALLBACK_LOSS_VALUE})

                loss_value = float(loss)
                if not np.isfinite(loss_value):
                    logger.warning(
                        f"Non-finite loss value detected: {loss_value}. "
                        f"Using fallback value {FALLBACK_LOSS_VALUE}."
                    )
                    loss_value = FALLBACK_LOSS_VALUE

                return jsonify({"loss": loss_value})

            if method == "aggregate":
                if parameters_list is None or len(parameters_list) == 0:
                    raise ValueError(
                        "aggregate requires a non-empty 'parameters_list' field"
                    )
                aggregated = self._invoke_model_method(
                    model_func=model_func,
                    method=method,
                    parameters=parameters,
                    parameters_list=parameters_list,
                    extra_fields=data,
                )
                logger.info(f"Aggregation completed successfully. Output: {len(aggregated)} bytes")
                return jsonify(
                    {"parameters": base64.b64encode(aggregated).decode("ascii")}
                )

            if method == "get_model_info":
                logger.debug(
                    f"get_model_info called on model type: "
                    f"{type(self.model).__name__}"
                )
                if hasattr(self.model, "get_model_info"):
                    model_info = model_func() or {}
                    logger.debug(
                        f"get_model_info returned keys: "
                        f"{list(model_info.keys())}"
                    )
                    return jsonify(model_info)
                logger.debug(
                    "Model does not implement get_model_info - returning empty config"
                )
                return jsonify({})

        except Exception as exc:
            # Attach the traceback at request scope before the framework
            # error handler converts the exception to a JSON response — the
            # file sink would otherwise lose stack context.
            logger.opt(exception=True).error(
                f"Error processing '{method}' request: {exc}"
            )
            raise

    def _invoke_model_method(
        self,
        *,
        model_func: Callable[..., Any],
        method: str,
        parameters: bytes | None,
        parameters_list: list[bytes] | None,
        extra_fields: dict[str, Any],
    ) -> Any:
        """
        Invoke a model method with the canonical positional payload and any
        optional request fields the method actually accepts.

        Forwards every key in ``extra_fields`` when the target accepts
        ``**kwargs``; otherwise filters to the keys present in its signature.
        Falls back to a positional-only call if the kwarg invocation raises
        a signature mismatch ``TypeError``.
        """
        if method == "train":
            positional_args: tuple[Any, ...] = (parameters,)
        elif method == "evaluate":
            positional_args = (parameters,)
        elif method == "aggregate":
            positional_args = (parameters_list,)
        else:
            positional_args = ()

        if not extra_fields:
            return model_func(*positional_args)

        try:
            signature = inspect.signature(model_func)
            params = signature.parameters
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )

            if accepts_var_kw:
                forwarded_kwargs = dict(extra_fields)
            else:
                forwarded_kwargs = {k: v for k, v in extra_fields.items() if k in params}

            ignored_keys = sorted(set(extra_fields) - set(forwarded_kwargs))
            if ignored_keys:
                logger.debug(
                    f"Ignoring unsupported fields for '{method}': {ignored_keys}"
                )

            if forwarded_kwargs:
                logger.debug(
                    f"Forwarding optional fields for '{method}': "
                    f"{sorted(forwarded_kwargs.keys())}"
                )
                return model_func(*positional_args, **forwarded_kwargs)

            return model_func(*positional_args)
        except TypeError as exc:
            message = str(exc)
            invocation_mismatch = (
                "unexpected keyword argument" in message
                or "positional argument" in message
                or "required positional argument" in message
            )
            if invocation_mismatch:
                logger.warning(
                    f"Invocation with optional fields failed for '{method}' ({exc}); "
                    "falling back to legacy positional call."
                )
                return model_func(*positional_args)
            raise

    # -------------------------------------------------------------------------
    # Server lifecycle
    # -------------------------------------------------------------------------

    def run(self) -> None:
        """
        Start the Flask development server.

        The server binds to ``0.0.0.0`` on the configured port so that it is
        accessible from outside the container in Docker-based deployments.
        """
        logger.info(
            f"{PRODUCT_NAME} v{get_product_version()} | "
            f"Starting FLock SDK server on port {self.port} "
            f"(debug={self.debug}) ..."
        )
        self.flask.run(host="0.0.0.0", port=self.port, debug=self.debug)
