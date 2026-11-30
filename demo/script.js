
/* =========================================
   CAROUSEL SETTINGS
========================================= */

// Change this value to adjust carousel rotation (milliseconds)
const CAROUSEL_INTERVAL = 5000;

// Animation duration in CSS is currently 700ms
const CAROUSEL_ANIMATION = 700;

// Images used in the carousel
const carouselImages = [
    "images/nba1.png",
    "images/nba2.png",
    "images/nba3.png",
    "images/nba4.png",
    "images/nba5.png",
    "images/nba6.png"
];

const carousel = document.getElementById("carousel");

let currentIndex = 0;
let isAnimating = false;


// Initialize the three visible images
function initializeCarousel() {

    for (let i = 0; i < 3; i++) {

        const img = document.createElement("img");

        img.src = carouselImages[i];
        img.alt = "NBA basketball image";

        img.style.left = `${i * 33.3333}%`;

        carousel.appendChild(img);
    }

    currentIndex = 3;
}


// Rotate images:
// - Rightmost image exits to the right.
// - Existing images shift one position right.
// - New image enters from the left.

function rotateCarousel() {

    if (isAnimating) return;

    isAnimating = true;

    const images = Array.from(carousel.children);

    const newImage = document.createElement("img");

    newImage.src = carouselImages[currentIndex];
    newImage.alt = "NBA basketball image";

    // Position new image just outside the left side
    newImage.style.left = "-33.3333%";

    carousel.appendChild(newImage);

    // Allow browser to register initial position
    newImage.offsetWidth;

    // Move existing images one position right
    images.forEach((img, index) => {
        img.style.left = `${(index + 1) * 33.3333}%`;
    });

    // Move new image into the first position
    newImage.style.left = "0%";

    // Remove old rightmost image after animation
    setTimeout(() => {

        images[2].remove();

        isAnimating = false;

    }, CAROUSEL_ANIMATION);

    // Advance to the next image
    currentIndex = (currentIndex + 1) % carouselImages.length;
}


// Start carousel
initializeCarousel();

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
