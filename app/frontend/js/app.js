
async function checkBackendHealth() {
    const statusText = document.getElementById("system-status");
    const statusDot = document.querySelector(".status-dot");

    try {
        const response = await fetch("/api/health");

        if (!response.ok) {
            throw new Error("Backend health check failed");
        }

        const data = await response.json();

        statusText.textContent = "Backend connected";
        statusDot.classList.add("online");

        console.log("Backend status:", data);

    } catch (error) {
        statusText.textContent = "Backend unavailable";
        console.error("Health check error:", error);
    }
}

document.addEventListener("DOMContentLoaded", () => {
    checkBackendHealth();
});
