// Shows a live preview of the chosen leaf image before it's uploaded.
document.addEventListener("DOMContentLoaded", () => {
    const input = document.getElementById("leaf_image");
    const preview = document.getElementById("preview");
    const labelText = document.getElementById("upload-label-text");

    if (!input) return;

    input.addEventListener("change", () => {
        const file = input.files[0];
        if (!file) return;

        const reader = new FileReader();
        reader.onload = (e) => {
            preview.src = e.target.result;
            preview.style.display = "block";
        };
        reader.readAsDataURL(file);

        if (labelText) {
            labelText.textContent = file.name;
        }
    });
});
