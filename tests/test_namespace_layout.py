from __future__ import annotations


def test_cli_namespace_exposes_main():
    from src.cli.app import main

    assert callable(main)


def test_application_services_namespace_exposes_current_implementations():
    from src.application.gateways.direct import DirectExecutionGateway
    from src.application.services.config_service import ConfigService
    from src.application.services.project_service import ProjectService

    assert DirectExecutionGateway.__module__ == "src.application.gateways.direct"
    assert ConfigService.__module__ == "src.application.services.config_service"
    assert ProjectService.__module__ == "src.application.services.project_service"


def test_http_namespace_exposes_fastapi_app():
    from src.http.app import app

    assert app.title == "RayRL Service API"
