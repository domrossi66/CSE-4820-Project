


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


/* =========================================
   PREDICTION FUNCTION
========================================= */

// This function will eventually connect to your trained model.

function predictWithModel(stats) {

    /*
        FUTURE MODEL INTEGRATION:

        Input:
        {
            pts: number,
            ast: number,
            reb: number,
            stl: number,
            fg: number
        }

        Send these statistics to your trained model.

        The model should return either:
        "WIN" or "LOSS"

        Example:
        return trainedModel.predict(stats);
    */


    // TEMPORARY PLACEHOLDER:
    // Randomly returns WIN or LOSS with equal probability.

    return Math.random() < 0.5 ? "WIN" : "LOSS";
}


/* =========================================
   HANDLE ENTER BUTTON
========================================= */

function predictGame() {

    // Collect input values
    const stats = {

        pts: Number(document.getElementById("pts").value),

        ast: Number(document.getElementById("ast").value),

        reb: Number(document.getElementById("reb").value),

        stl: Number(document.getElementById("stl").value),

        fg: Number(document.getElementById("fg").value)

    };


    // Make sure every input has been filled out
    const inputs = ["pts", "ast", "reb", "stl", "fg"];

    for (const id of inputs) {

        if (document.getElementById(id).value === "") {

            alert("Please enter all five statistics.");

            return;
        }
    }


    // Get prediction
    const result = predictWithModel(stats);


    // Display verdict
    const verdict = document.getElementById("verdict");

    verdict.textContent = result;

    // Reset previous colors
    verdict.classList.remove("win", "loss");

    // Apply appropriate color
    if (result === "WIN") {

        verdict.classList.add("win");

    } else {

        verdict.classList.add("loss");

    }

}
