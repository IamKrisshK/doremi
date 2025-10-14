const fetchBtn = document.getElementById("fetchBtn");
const responseP = document.getElementById("response");

fetchBtn.addEventListener("click", async () => {
  try {
    const res = await fetch("https://doremi-backend-oww2.onrender.com/");
    if (!res.ok) throw new Error("Network response was not OK");
    const data = await res.json();
    responseP.textContent = data.message;
  } catch (error) {
    responseP.textContent = "Error: " + error.message;
  }
});
