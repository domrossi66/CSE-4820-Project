


/* =========================================
   CAROUSEL SETTINGS
========================================= */

// Time between rotations (milliseconds)
const CAROUSEL_INTERVAL = 5000;

// Speed of sliding animation (milliseconds)
const ANIMATION_SPEED = 800;

// Number of original images
const TOTAL_IMAGES = 6;

// Get carousel track
const track = document.getElementById("carousel-track");

// Current position
let currentIndex = 0;

// Prevent overlapping animations
let isAnimating = false;


// Rotate carousel
function rotateCarousel() {

    if (isAnimating) return;

    isAnimating = true;

    currentIndex++;

    // Slide entire track left by one image width
    track.style.transition =
        `transform ${ANIMATION_SPEED}ms ease-in-out`;

    track.style.transform =
        `translateX(-${currentIndex * (100 / 3)}%)`;

    // After animation finishes
    setTimeout(() => {

        // If we reached the cloned image
        if (currentIndex === TOTAL_IMAGES) {

            // Disable transition
            track.style.transition = "none";

            // Instantly reset to the first image
            currentIndex = 0;

            track.style.transform = "translateX(0)";

        }

        isAnimating = false;

    }, ANIMATION_SPEED);

}


// Start carousel
setInterval(rotateCarousel, CAROUSEL_INTERVAL);

async function predictGame() {

    const features = [
        "FG_PCT_home",
        "FT_PCT_home",
        "FG3_PCT_home",
        "AST_home",
        "REB_home"
    ];

    const stats = {};

    for (const feature of features) {
        const value = document.getElementById(feature).value;

        if (value === "") {
            alert("Please enter all five statistics.");
            return;
        }

        stats[feature] = value;
    }

    try {
        console.log("Sending statistics to Python:", stats);

        const prediction = await window.pywebview.api.predict(stats);

        console.log("Model prediction:", prediction);

        const verdictElement = document.getElementById("verdict");

        if (prediction === 1 || prediction === "1") {
            verdictElement.textContent = "WIN";
            verdictElement.style.color = "green";
        }
        else if (prediction === 0 || prediction === "0") {
            verdictElement.textContent = "LOSS";
            verdictElement.style.color = "red";
        }
        else {
            console.error("Unexpected prediction:", prediction);
            alert("The model returned an unexpected result.");
        }

    } catch (error) {
        console.error("Prediction error:", error);
        alert("There was an error communicating with the Python model.");
    }
}