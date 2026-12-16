from desktop_env.providers.base import VMManager, Provider

def create_vm_manager_and_provider(provider_name, region, use_proxy=False):
    if provider_name.lower().strip() != "docker":
        raise NotImplementedError("This ROSWorld release supports the Docker Ubuntu provider")
    from desktop_env.providers.docker.manager import DockerVMManager
    from desktop_env.providers.docker.provider import DockerProvider
    return DockerVMManager(), DockerProvider(region)
