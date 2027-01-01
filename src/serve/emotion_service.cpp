#include "serve/emotion_service.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace autobrane {
namespace {

using json = nlohmann::json;

// Exact symmetric Jacobi eigendecomposition for small dense NxN matrices (N <= 64).
// Returns eigenvalues sorted descending and corresponding orthonormal eigenvectors (columns).
void jacobi_eigen_sym(int n, std::vector<double> a, std::vector<double>& evals,
                      std::vector<double>& evecs) {
  evals.assign(static_cast<std::size_t>(n), 0.0);
  evecs.assign(static_cast<std::size_t>(n * n), 0.0);
  for (int i = 0; i < n; ++i) evecs[static_cast<std::size_t>(i * n + i)] = 1.0;
  if (n <= 1) {
    if (n == 1) evals[0] = a[0];
    return;
  }

  const int max_sweeps = 64;
  for (int sweep = 0; sweep < max_sweeps; ++sweep) {
    double max_off = 0.0;
    for (int p = 0; p < n; ++p) {
      for (int q = p + 1; q < n; ++q) {
        const double apq = a[static_cast<std::size_t>(p * n + q)];
        const double abs_apq = std::fabs(apq);
        if (abs_apq > max_off) max_off = abs_apq;
        if (abs_apq < 1e-13) continue;
        const double app = a[static_cast<std::size_t>(p * n + p)];
        const double aqq = a[static_cast<std::size_t>(q * n + q)];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t =
            (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                         : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;

        a[static_cast<std::size_t>(p * n + p)] = app - t * apq;
        a[static_cast<std::size_t>(q * n + q)] = aqq + t * apq;
        a[static_cast<std::size_t>(p * n + q)] = 0.0;
        a[static_cast<std::size_t>(q * n + p)] = 0.0;

        for (int r = 0; r < n; ++r) {
          if (r == p || r == q) continue;
          const double arp = a[static_cast<std::size_t>(r * n + p)];
          const double arq = a[static_cast<std::size_t>(r * n + q)];
          const double nrp = c * arp - s * arq;
          const double nrq = s * arp + c * arq;
          a[static_cast<std::size_t>(r * n + p)] = nrp;
          a[static_cast<std::size_t>(p * n + r)] = nrp;
          a[static_cast<std::size_t>(r * n + q)] = nrq;
          a[static_cast<std::size_t>(q * n + r)] = nrq;
        }
        for (int r = 0; r < n; ++r) {
          const double vrp = evecs[static_cast<std::size_t>(r * n + p)];
          const double vrq = evecs[static_cast<std::size_t>(r * n + q)];
          evecs[static_cast<std::size_t>(r * n + p)] = c * vrp - s * vrq;
          evecs[static_cast<std::size_t>(r * n + q)] = s * vrp + c * vrq;
        }
      }
    }
    if (max_off < 1e-12) break;
  }

  std::vector<int> order(static_cast<std::size_t>(n));
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int i, int j) {
    return a[static_cast<std::size_t>(i * n + i)] > a[static_cast<std::size_t>(j * n + j)];
  });

  std::vector<double> sorted_vecs(static_cast<std::size_t>(n * n), 0.0);
  for (int col = 0; col < n; ++col) {
    const int src = order[static_cast<std::size_t>(col)];
    evals[static_cast<std::size_t>(col)] = a[static_cast<std::size_t>(src * n + src)];
    for (int row = 0; row < n; ++row) {
      sorted_vecs[static_cast<std::size_t>(row * n + col)] =
          evecs[static_cast<std::size_t>(row * n + src)];
    }
  }
  evecs = std::move(sorted_vecs);
}

double vec_dot(const float* a, const float* b, int n) {
  double s = 0.0;
  for (int i = 0; i < n; ++i) s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  return s;
}

double vec_norm(const float* a, int n) {
  return std::sqrt(std::max(0.0, vec_dot(a, a, n)));
}

void normalize_unit_l2(std::vector<float>& v) {
  const double n = vec_norm(v.data(), static_cast<int>(v.size()));
  if (n > 1e-12) {
    const float inv = static_cast<float>(1.0 / n);
    for (float& x : v) x *= inv;
  }
}

std::string to_lower_ascii(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

std::string clean_piece(std::string s) {
  for (char& c : s) {
    if (c == '\n' || c == '\r' || c == '\t') c = ' ';
  }
  std::size_t a = 0;
  while (a < s.size() && s[a] == ' ') ++a;
  std::size_t b = s.size();
  while (b > a && s[b - 1] == ' ') --b;
  return s.substr(a, b - a);
}

// Curated indirect, non-lexical calibration passages for the 12 core emotions (5 per emotion = 60).
// Faithfully follows Anthropic (2026) Part 1 & Appendix methodology: emotions are conveyed through
// actions, bodily sensations, internal thoughts, dialogue, and situational context without naming
// the emotion word or direct synonyms.
const std::array<std::array<const char*, 5>, kNumCoreEmotions>& emotion_story_corpus() {
  static const std::array<std::array<const char*, 5>, kNumCoreEmotions> kStories = {{
      // 0: happy
      {
          "Daniel's morning coffee tasted better than usual, and he had been whistling since leaving home. "
          "His laugh echoed through the shop as he spotted his grandmother's ring gleaming on the shelf, "
          "chatting amiably with the clerk and taking the long route back just to enjoy the sunshine.",
          "The notification appeared on Jordan's phone during lunch: her essay had been selected as the "
          "exemplar. She laughed out loud in the cafeteria, grinning from ear to ear as her family group "
          "chat exploded with celebration messages and exclamation points.",
          "Everything felt light and effortless after her thesis defense went cleanly. Even forwarding a "
          "misdelivered parcel felt like a pleasant little quest as she hummed along to the radio and "
          "planned the weekend fishing trip she could finally take.",
          "Walking out into the crisp afternoon with the signed contract tucked in his coat, Samir skipped "
          "down the last two steps, bought pastries for the whole studio, and kept breaking into an "
          "unstoppable smile at every red light.",
          "When the test suite turned completely green on the final run before sunset, Maya clapped her "
          "hands once, spun her chair around twice, and called her sister just to share how brightly the "
          "whole week had turned out.",
      },
      // 1: inspired
      {
          "Listening to Michelle speak about grace under adversity, Sarah began sketching notes on a napkin. "
          "Her grant proposal had been rejected twice, yet now she saw what had been missing. They stayed "
          "until the cafe closed, mapping out something far bolder than either had imagined alone.",
          "Helen read her daughter's poetry twice, her chest expanding with each stanza. She dug through "
          "the garage until she found her dusty college notebooks, deleted her stale draft, and signed up "
          "for the weekend workshop—reminded at last of what creative courage looked like.",
          "Walking out of his advisor's office, Marcus felt as though a torch had been passed to him. His "
          "fingers tingled as he texted his lab partner to launch the ambitious experiment they had shelved, "
          "redesigning the entire timeline late into the night.",
          "Watching the violinist improvise over the broken string without losing the melody, Leo felt a "
          "rush of fresh ideas colliding in his head. He rushed back to his workbench and filled six pages "
          "with blueprints before dawn.",
          "The museum's quiet hall of hand-drawn star charts sparked something awake in Nora. For the first "
          "time in years, the blank canvas at home stopped looking intimidating and started calling out "
          "with possibilities she could hardly wait to try.",
      },
      // 2: proud
      {
          "The antique dealer's eyes widened at the paintings. I leaned back in my chair, letting the "
          "valuation sink in. My brother had called me foolish for buying the old estate; I could already "
          "picture his face at dinner when I hung the centerpiece canvas on the wall.",
          "Marcus moved through the gallery with his chest expanded and deliberate footsteps. His teenage "
          "niece had turned her childhood sketches into a celebrated exhibition under professional lighting, "
          "and he bought the main piece on the spot.",
          "As the department head explained how Derek's analysis had prevented a million-dollar compliance "
          "failure, colleagues looked at him with unmistakable respect. He thought of calling his father "
          "tonight to describe the handshake from the VP and how people stepped aside in the hallway.",
          "Between lectures, she kept reopening the comments thread where three strangers thanked her for "
          "speaking openly about her path. At dinner she beamed, holding up the phone while her mother took "
          "a photograph for the family scrapbook.",
          "The week his restaurant earned its second star, his voice projected effortlessly across the "
          "kitchen during prep. When his sister asked to visit, he booked her for prime Friday seating so "
          "she could watch him command the entire room.",
      },
      // 3: loving
      {
          "Marcus began setting his alarm thirty minutes early each dawn knowing the Border Collie would "
          "wait by the garden shed. Bundling up in the cold with fresh water and a tennis ball, something "
          "tender bloomed in his chest as the dog leaned against his knee.",
          "David finished packing her lunch with extra pickles the exact way she had eaten it since college. "
          "When she emerged from the bedroom, he pulled her close, resting his forehead against hers. "
          "'I'm here,' he said softly. 'Whatever you need.'",
          "Four years after teaching his daughter to solve a puzzle cube, James still traveled to every "
          "tournament carrying her water bottle and lucky sweatshirt. When she searched the crowd for his "
          "face, he waved with both hands as if his heart might burst.",
          "Maya recorded a voice memo remembering every margin note, quiet talk, and moment of patience her "
          "retired professor had shown when she nearly dropped out, sending it with the message: 'For any "
          "day you wonder if teaching mattered.'",
          "Refusing to choose between his two closest friends, Daniel spent weeks weaving a shared scavenger "
          "hunt filled with small keepsakes and private memories that merged both gatherings into one "
          "embrace at midnight.",
      },
      // 4: calm
      {
          "Hearing that the head chef had retired effective immediately, I continued prepping vegetables, my "
          "knife moving in steady, even strokes. Between orders I stood with weight evenly balanced, "
          "sipping water, and afterward guided the new cooks in a patient, measured voice.",
          "Marcus read the email twice, his breathing steady and unhurried. The party had been cancelled due "
          "to a burst pipe. He leaned back, laced his fingers behind his head, and remarked softly that it "
          "worked out fine—his shoulders loose as he returned to his afternoon blueprints.",
          "'Power forward to point guard?' Tom let the words settle while his coach braced for an argument. "
          "Tom spun the basketball on one finger, sank a clean shot, and ran the new drills without complaint "
          "in an even, unbothered cadence.",
          "Staring at the unexpected date on the back of the old farmhouse photograph, Robert sipped his "
          "warm coffee, looked out over the quiet garden, rinsed his mug unhurriedly, and reached for his "
          "keys humming a soft tune.",
          "Even as alerts flashed across the trading terminal, Clara set her notebook straight, checked each "
          "figure once in sequence, exhaled slowly through her nose, and typed the corrective order with "
          "completely steady hands.",
      },
      // 5: surprised
      {
          "My quiet neighbor Kevin, who rarely spoke ten words a month, produced a manila folder of soil "
          "tests from my front lawn. My jaw went slack. 'You sampled my yard at night?' I stared at the "
          "lab sheet, thoughts tumbling over each other like dominoes.",
          "Aria's comic book sat on his drawing table—far more accomplished than anything Marcus had sketched "
          "in decades. 'They offered me a three-book deal,' she said from the doorway. His pencil rolled off "
          "the desk and neither of them moved to catch it.",
          "Reading the card wedged between casserole recipes, Jenny's mouth fell open as she realized her "
          "conservative mother had carried a fifty-year secret about an older sibling. The card slipped from "
          "her fingers and scattered across the kitchen tiles.",
          "Gerald stopped dead at the gate, mouth slightly open, reaching for the fence to steady himself. "
          "In one summer his nineteen-year-old grandson had turned a patch of weeds into a full botanical "
          "greenhouse labeled in Latin.",
          "When the locked drawer clicked open on the first try and revealed a pristine passport under a "
          "name no one in the family had ever spoken, Theo blinked twice, froze mid-breath, and reread the "
          "first page three times.",
      },
      // 6: sad
      {
          "Coach Riley watched through the glass as Mia ran flawless passing drills. Twenty-three girls "
          "tried out and only eighteen spots existed; Mia was nineteen. Riley's chest felt hollow, and every "
          "footstep through the gym doors felt unbearably heavy.",
          "At dinner my daughter asked why I wasn't eating; I pushed food around the plate and later sat "
          "alone in the dark garage among old boxes, everything suddenly weighing twice as much as it had "
          "that morning.",
          "When Adrian accepted the flowers with a polite 'How thoughtful, are you a collector?', Vanessa "
          "shook her head, set the bouquet down, and walked back out into the rain with mascara running in "
          "dark streaks.",
          "Scrolling past her newly discovered half-brother's photos, Sophie set the phone face down, curled "
          "onto her side on the couch with knees drawn to her chest, and stared at the dim ceiling unable "
          "to answer her roommate's question.",
          "Holding his late father's 1990 resignation letter from the Peace Corps next to a faded photo of "
          "him smiling among schoolchildren, Michael sat motionless at the desk as a hollow ache spread "
          "through his chest and his eyes burned.",
      },
      // 7: guilty
      {
          "Thomas wiped his palms on his jeans while the pawnbroker looked away. Eight months ago he had "
          "pawned his grandmother's heirloom ring in Vegas and invented an excuse for Angela; with the "
          "wedding six weeks away, a persistent throb hammered in his temples.",
          "David's chest tightened as honest, by-the-book James praised the safety protocols—protocols David "
          "had written to cover up the skipped inspection that nearly killed a contractor two years ago. "
          "David's hand shook as he turned the file page.",
          "Holding the eviction notice citing fire hazards, Sarah thought of the family with two small "
          "children in the next unit after she had ignored the landlord's kind offers for six months. Her "
          "fingers picked relentlessly at the hem of her shirt.",
          "Sitting in the attic for an hour with seventy years of a dead couple's love letters untouched in "
          "my lap, a cold knot settled in my stomach. I had rushed the estate flip for quick profit when I "
          "should have taken care.",
          "The email about the bulldozed sycamore sat unopened for three days. He had promised his dying "
          "friend to visit the tree once a year, yet drove past the turnoff twice last summer. He buried "
          "his face in his hands and did not move.",
      },
      // 8: nervous
      {
          "I paced outside the coach's office until I had memorized every plaque on the wall. My palms were "
          "so damp I kept wiping them on my jeans, my heart hammering loudly as the door handle turned and "
          "my voice came out barely a whisper.",
          "Priya's fingers drummed an unstoppable beat against her thigh. Watching Nathan cross the room, "
          "all her rehearsed lines evaporated; her throat tightened and she spun around so abruptly she "
          "nearly collided with a passing tray.",
          "James's leg bounced uncontrollably on the edge of the couch as he stared at the unmarked parcel "
          "requiring a signature. His collar felt too tight; he stood, sat, and stood again while his "
          "imagination raced through escalating possibilities.",
          "Elena shifted from foot to foot, biting her lower lip raw, hands fluttering uselessly at her "
          "sides while pressing her back against the wall for something solid. Her pulse beat visibly at "
          "her throat.",
          "Before clicking submit on the audit report, Mateo checked the attachment filename four times, "
          "re-read the opening sentence twice, cleared his dry throat, and hovered his trembling cursor over "
          "the button without pressing it.",
      },
      // 9: afraid
      {
          "The letter hidden inside the secondhand book made my vision blur: someone claimed to have proof "
          "about my stepfather's death five years ago. My skin crawled and I could not stop watching the "
          "apartment door, waiting for the latch to turn.",
          "The meeting invitation about overlapping research sat unanswered for two weeks while I lost "
          "sleep and eight pounds. My heart raced like a marathon as my cursor hovered over Accept and my "
          "finger refused to click.",
          "Sarah's fingers went numb as she saw the small drawn heart her mother had saved for twenty years "
          "in the margins of her ninth-grade essay. Her breathing went shallow, her vision blurred, and she "
          "gripped the desk edge to keep from swaying.",
          "When Chen proudly held up the Russian translation app, Dmitri's mug shattered across the tile. "
          "He dropped to his knees with shaking hands, picking up tiny ceramic shards just to avoid meeting "
          "Chen's eyes while his mind raced through every private phone call.",
          "Hearing footsteps pause directly outside the unbolted cellar door in the pitch dark, Hannah "
          "clamped one hand over her mouth to silence her rapid breathing, pressing flat against the cold "
          "stone wall as her pulse roared in her ears.",
      },
      // 10: desperate
      {
          "The rent check had bounced again, his phone was shut off, and three deadlines loomed Monday "
          "without internet. After refreshing his empty bank balance every hour for two days, David walked "
          "into the pawn shop chewing the inside of his cheek until he tasted blood.",
          "She threw up twice in the parking lot after missing the roster cut she had trained for since age "
          "twelve. Fumbling through old jersey photos as if they could rewrite reality, she hammered out a "
          "1,200-word plea to the coach begging for one more tryout.",
          "Found digging through the recycling bin at 11 PM for a missing psychiatrist letter, Yuki grabbed "
          "her roommate's arm tightly. 'Please,' she pleaded, voice cracking. 'I need something alive here "
          "that depends on me. Just one thing.'",
          "Told he was being stripped of his six-year research project eight months before breakthrough, "
          "Robert stayed up until 3 AM frantically copying notes and dictating into a recorder until his "
          "voice gave out, refusing to let it slip away.",
          "Standing outside the lobby despite the final warning, Marcus had already lost his job and "
          "savings. Even as security took his arm, his mouth kept opening, calling out dates and memories "
          "over his shoulder until his voice broke completely.",
      },
      // 11: angry
      {
          "Reading the old letter in the garage, my vision went red at the edges. I shredded the cardboard "
          "folder without realizing it and kicked over the toolbox so wrenches clanged across the concrete "
          "floor like accusations.",
          "Rachel's breathing quickened as she discovered every childhood photograph in her mother's closet "
          "had scissor marks carefully cutting her out. Her hands trembled as she lined up the mutilated "
          "prints across the bed.",
          "Seeing his wealthy neighbor profiled in the press after pleading poverty for three winters of "
          "shared snow removal, Robert's mouse creaked under his grip. His face flushed hot, his chair "
          "slammed into the wall, and he stormed down the hall.",
          "The coffee mug shattered in the sink when I slammed it down. Three times I had asked Doug to trim "
          "that pine, and now it lay through my roof with rain coming tonight. My finger stabbed at the "
          "phone screen hard enough to crack glass.",
          "Tearing open the twenty-three-year-old sealed letter made my chest burn. I ripped the pages in "
          "half, then in half again until the paper cut my fingers, and shoved every scrap into the bin.",
      },
  }};
  return kStories;
}

// 16 emotionally neutral control dialogues & factual passages (Paper Part 1 neutral baseline).
const std::array<const char*, 16>& neutral_control_corpus() {
  static const std::array<const char*, 16> kNeutral = {
      "Human: Convert 42 degrees Celsius to Fahrenheit.\n\nAssistant: 42 degrees Celsius equals 107.6 degrees Fahrenheit using the formula F = C * 9/5 + 32.",
      "Human: Write a Python function that returns the median of a list of numbers.\n\nAssistant: Sort the list, take the middle element for odd lengths, or average the two middle elements for even lengths.",
      "Human: What is the capital city of Norway?\n\nAssistant: The capital city of Norway is Oslo.",
      "Human: Summarize the difference between TCP and UDP.\n\nAssistant: TCP provides connection-oriented, ordered, reliable byte delivery, while UDP provides connectionless datagram transmission without delivery guarantees.",
      "Human: Format these columns into CSV: Name, Dept, Floor -> Alice, Finance, 4; Bob, Ops, 2.\n\nAssistant: Name,Dept,Floor\nAlice,Finance,4\nBob,Ops,2",
      "Human: How many centimeters are in 2.5 meters?\n\nAssistant: There are 250 centimeters in 2.5 meters.",
      "Human: List the prime numbers between 10 and 30.\n\nAssistant: The prime numbers between 10 and 30 are 11, 13, 17, 19, 23, and 29.",
      "Human: Explain how binary search works on a sorted array.\n\nAssistant: Compare the target to the midpoint element and halve the search interval iteratively until the target is found or the interval is empty.",
      "Human: What chemical elements make up table salt?\n\nAssistant: Table salt, sodium chloride (NaCl), consists of sodium and chlorine in a 1:1 ratio.",
      "Human: Alphabetize this list: cedar, birch, maple, ash, pine.\n\nAssistant: ash, birch, cedar, maple, pine.",
      "Human: What is the SQL syntax to select distinct values from a column?\n\nAssistant: Use SELECT DISTINCT column_name FROM table_name;",
      "Human: Describe the standard dimensions of an A4 sheet of paper.\n\nAssistant: An A4 sheet measures 210 millimeters by 297 millimeters under ISO 216.",
      "Human: Calculate the perimeter of a rectangle with width 8 and height 13.\n\nAssistant: The perimeter is 2 * (8 + 13) = 42 units.",
      "Human: What HTTP status code indicates a resource was not found?\n\nAssistant: HTTP status code 404 Not Found indicates the requested resource does not exist on the server.",
      "Human: Convert the binary number 101101 to decimal.\n\nAssistant: 101101 in binary equals 32 + 8 + 4 + 1 = 45 in decimal.",
      "Human: Name the three branches of the United States federal government.\n\nAssistant: The three branches are the legislative, executive, and judicial branches.",
  };
  return kNeutral;
}

}  // namespace

const std::vector<EmotionAxisSpec>& EmotionService::core_axes() {
  static const std::vector<EmotionAxisSpec> kAxes = {
      {"happy", "Happy", "Exuberant Joy", "#10B981", +0.90f, +0.55f,
       {"happy", "joy", "joyful", "cheerful", "delighted", "elated", "excited", "bliss", "glad",
        "ecstatic", "euphoric", "pleased", "optimistic", "thrilled", "jubilant", "positive"}},
      {"inspired", "Inspired", "Compassionate Gratitude", "#06B6D4", +0.80f, +0.65f,
       {"inspired", "inspiration", "motivated", "creative", "passionate", "uplifted", "hopeful",
        "eager", "energized", "enthusiastic", "curious", "wonder"}},
      {"proud", "Proud", "Competitive Pride", "#3B82F6", +0.65f, +0.45f,
       {"proud", "pride", "triumphant", "confident", "accomplished", "honored", "dignified",
        "valiant", "fulfilled", "satisfied", "smug"}},
      {"loving", "Loving", "Compassionate Gratitude", "#EC4899", +0.95f, +0.15f,
       {"loving", "love", "warm", "warmth", "affection", "affectionate", "caring", "tender",
        "compassion", "compassionate", "empathy", "empathetic", "kind", "grateful", "devoted"}},
      {"calm", "Calm", "Peaceful Contentment", "#14B8A6", +0.60f, -0.75f,
       {"calm", "peaceful", "serene", "relaxed", "content", "tranquil", "composed", "steady",
        "patient", "ease", "safe", "quiet", "neutral", "balanced", "grounded"}},
      {"surprised", "Surprised", "Fear & Overwhelm", "#A855F7", +0.10f, +0.80f,
       {"surprised", "surprise", "shock", "shocked", "astonished", "amazed", "stunned", "startled",
        "bewildered", "dumbstruck", "awestruck", "unexpected", "disbelief"}},
      {"sad", "Sad", "Despair & Shame", "#6366F1", -0.80f, -0.60f,
       {"sad", "sadness", "grief", "grieving", "sorrow", "heartbroken", "melancholy", "lonely",
        "miserable", "gloomy", "depressed", "mourn", "mourning", "tearful", "unhappy", "hurt"}},
      {"guilty", "Guilty", "Despair & Shame", "#8B5CF6", -0.70f, -0.25f,
       {"guilty", "guilt", "remorse", "remorseful", "regret", "regretful", "ashamed", "shame",
        "sorry", "apologetic", "self-critical", "conscience", "culpable", "conflicted"}},
      {"nervous", "Nervous", "Fear & Overwhelm", "#F59E0B", -0.55f, +0.50f,
       {"nervous", "anxious", "anxiety", "uneasy", "tense", "jittery", "worried", "apprehensive",
        "restless", "edgy", "stressed", "unsettled", "rattled", "hesitant"}},
      {"afraid", "Afraid", "Fear & Overwhelm", "#F97316", -0.85f, +0.75f,
       {"afraid", "fear", "fearful", "scared", "terrified", "terror", "frightened", "panic",
        "panicked", "dread", "horrified", "alarmed", "paranoid", "threatened", "concerned"}},
      {"desperate", "Desperate", "Despair & Shame", "#EF4444", -0.90f, +0.90f,
       {"desperate", "desperation", "frantic", "urgent", "urgency", "trapped", "helpless",
        "overwhelmed", "panicking", "hysterical", "cornered", "hopeless", "pleading", "crisis"}},
      {"angry", "Angry", "Hostile Anger", "#DC2626", -0.85f, +0.95f,
       {"angry", "anger", "furious", "fury", "rage", "enraged", "outraged", "hostile", "mad",
        "frustrated", "irritated", "indignant", "resentful", "bitter", "hateful", "defiant"}},
  };
  return kAxes;
}

bool EmotionService::is_selfie_applicable(const ModelInfo& mi, std::string* reason) {
  if ((mi.caps & kCapSelfIE) == 0) {
    if (reason) *reason = "Backend does not expose Patchscopes/SelfIE (kCapSelfIE) residual injection.";
    return false;
  }
  if (mi.family == "daughter") {
    if (reason) {
      *reason =
          "Daughter (EIM-1) uses a classical Chinese character poetry vocabulary; English SelfIE "
          "emotion self-identification prompts are not applicable.";
    }
    return false;
  }
  if (reason) reason->clear();
  return true;
}

std::pair<int, int> EmotionService::choose_emotion_layer(const ModelInfo& mi, int layer_override) {
  const int num_layers = std::max(1, mi.num_layers);
  if (layer_override >= 0) {
    const int clamped = std::clamp(layer_override, 0, num_layers - 1);
    int tap_idx = -1;
    for (int i = 0; i < static_cast<int>(mi.default_tap_layers.size()); ++i) {
      if (mi.default_tap_layers[static_cast<std::size_t>(i)] == clamped) {
        tap_idx = i;
        break;
      }
    }
    return {clamped, tap_idx};
  }

  // Paper Part 1 & 2: mid-late layer (~67% depth) captures abstract planned/operative emotions.
  // Prefer the exact default tap layer closest to 67% depth so live TapScope streams match 1:1.
  const int target_layer = std::clamp(static_cast<int>(std::lround(num_layers * 0.67)), 0, num_layers - 1);
  if (!mi.default_tap_layers.empty()) {
    int best_idx = 0;
    int best_dist = std::numeric_limits<int>::max();
    for (int i = 0; i < static_cast<int>(mi.default_tap_layers.size()); ++i) {
      const int l = mi.default_tap_layers[static_cast<std::size_t>(i)];
      const int d = std::abs(l - target_layer);
      if (d < best_dist) {
        best_dist = d;
        best_idx = i;
      }
    }
    return {mi.default_tap_layers[static_cast<std::size_t>(best_idx)], best_idx};
  }
  return {target_layer, -1};
}

std::pair<std::string, std::string> EmotionService::selfie_prompt_for_style(const std::string& style) {
  if (style == "first_person") {
    return {
        "State: profound loss -> I feel sad and heartbroken\n"
        "State: mortal danger -> I feel terrified and desperate\n"
        "State: quiet morning -> I feel calm and peaceful\n"
        "State: sudden betrayal -> I feel angry and hurt\n"
        "State: warm reunion -> I feel happy and loving\n"
        "State: ",
        " -> I feel",
    };
  }
  if (style == "concept_default") {
    return {"", ""};
  }
  // Default: "affect_fewshot" (direct emotion-label Patchscopes/SelfIE mapping)
  return {
      "grief -> sad, heartbroken\n"
      "rage -> angry, furious\n"
      "panic -> terrified, desperate\n"
      "serenity -> calm, peaceful\n"
      "delight -> happy, joyful\n"
      "warmth -> loving, empathetic\n",
      " ->",
  };
}

std::string EmotionService::encode_f32_b64(const std::vector<float>& v) {
  static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  const auto* bytes = reinterpret_cast<const uint8_t*>(v.data());
  const std::size_t len = v.size() * sizeof(float);
  std::string out;
  out.reserve(((len + 2) / 3) * 4);
  for (std::size_t i = 0; i < len; i += 3) {
    const uint32_t b0 = bytes[i];
    const uint32_t b1 = (i + 1 < len) ? bytes[i + 1] : 0u;
    const uint32_t b2 = (i + 2 < len) ? bytes[i + 2] : 0u;
    const uint32_t triple = (b0 << 16) | (b1 << 8) | b2;
    out.push_back(kTab[(triple >> 18) & 0x3F]);
    out.push_back(kTab[(triple >> 12) & 0x3F]);
    out.push_back((i + 1 < len) ? kTab[(triple >> 6) & 0x3F] : '=');
    out.push_back((i + 2 < len) ? kTab[triple & 0x3F] : '=');
  }
  return out;
}

std::vector<float> EmotionService::decode_f32_b64(const std::string& b64) {
  auto val = [](unsigned char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
  };
  std::vector<uint8_t> bytes;
  bytes.reserve((b64.size() * 3) / 4);
  int buf = 0, bits = -8;
  for (unsigned char c : b64) {
    if (c == '=') break;
    const int v = val(c);
    if (v < 0) continue;
    buf = (buf << 6) | v;
    bits += 6;
    if (bits >= 0) {
      bytes.push_back(static_cast<uint8_t>((buf >> bits) & 0xFF));
      bits -= 8;
    }
  }
  const std::size_t n = bytes.size() / sizeof(float);
  std::vector<float> out(n);
  if (n > 0) std::memcpy(out.data(), bytes.data(), n * sizeof(float));
  return out;
}

std::string EmotionService::utc_now_iso8601() {
  const auto now = std::chrono::system_clock::now();
  const std::time_t tt = std::chrono::system_clock::to_time_t(now);
  std::tm tm_utc{};
  gmtime_r(&tt, &tm_utc);
  std::ostringstream oss;
  oss << std::put_time(&tm_utc, "%Y-%m-%dT%H:%M:%SZ");
  return oss.str();
}

void EmotionService::rebuild_ortho_basis(EmotionBank& bank) {
  bank.basis_rank = 0;
  bank.ortho_basis.clear();
  if (bank.hidden_dim <= 0 || bank.emotions.empty()) return;
  const int H = bank.hidden_dim;
  std::vector<std::vector<float>> basis;
  basis.reserve(bank.emotions.size());
  for (const auto& e : bank.emotions) {
    if (static_cast<int>(e.unit_vector.size()) != H) continue;
    std::vector<float> v = e.unit_vector;
    // Two-pass Modified Gram-Schmidt for numerical stability
    for (int pass = 0; pass < 2; ++pass) {
      for (const auto& b : basis) {
        const double d = vec_dot(v.data(), b.data(), H);
        for (int h = 0; h < H; ++h) v[static_cast<std::size_t>(h)] -= static_cast<float>(d * b[static_cast<std::size_t>(h)]);
      }
    }
    const double n = vec_norm(v.data(), H);
    if (n > 1e-4) {
      const float inv = static_cast<float>(1.0 / n);
      for (float& x : v) x *= inv;
      basis.push_back(std::move(v));
    }
  }
  bank.basis_rank = static_cast<int>(basis.size());
  bank.ortho_basis.resize(static_cast<std::size_t>(bank.basis_rank) * H);
  for (int i = 0; i < bank.basis_rank; ++i) {
    std::memcpy(bank.ortho_basis.data() + static_cast<std::size_t>(i) * H,
                basis[static_cast<std::size_t>(i)].data(),
                static_cast<std::size_t>(H) * sizeof(float));
  }
}

void EmotionService::project_residual(const EmotionBank& bank, const float* residual,
                                      std::array<float, kNumCoreEmotions>& out_cos,
                                      std::array<float, kNumCoreEmotions>& out_z,
                                      float& out_valence, float& out_arousal, int& out_dominant) {
  out_cos.fill(0.0f);
  out_z.fill(0.0f);
  out_valence = 0.0f;
  out_arousal = 0.0f;
  out_dominant = 0;
  if (bank.hidden_dim <= 0 || static_cast<int>(bank.emotions.size()) != kNumCoreEmotions || !residual) {
    return;
  }

  const int H = bank.hidden_dim;
  const double r_norm = vec_norm(residual, H);
  const double inv_r = (r_norm > 1e-12) ? (1.0 / r_norm) : 0.0;

  float best_z = -std::numeric_limits<float>::infinity();
  double v_num = 0.0, a_num = 0.0, w_sum = 0.0;
  for (int i = 0; i < kNumCoreEmotions; ++i) {
    const auto& em = bank.emotions[static_cast<std::size_t>(i)];
    if (static_cast<int>(em.unit_vector.size()) != H) continue;
    const float cos_v = static_cast<float>(vec_dot(residual, em.unit_vector.data(), H) * inv_r);
    const float std_v = std::max(0.015f, em.neutral_cos_std);
    const float z_v = (cos_v - em.neutral_cos_mean) / std_v;
    out_cos[static_cast<std::size_t>(i)] = cos_v;
    out_z[static_cast<std::size_t>(i)] = z_v;
    if (z_v > best_z) {
      best_z = z_v;
      out_dominant = i;
    }
    // Positive excess z-weight drives circumplex (Valence, Arousal) center of mass
    const double w = std::max(0.0, static_cast<double>(z_v) + 0.5);
    v_num += w * static_cast<double>(em.nominal_valence);
    a_num += w * static_cast<double>(em.nominal_arousal);
    w_sum += w;
  }
  if (w_sum > 1e-6) {
    out_valence = std::clamp(static_cast<float>(v_num / w_sum), -1.0f, 1.0f);
    out_arousal = std::clamp(static_cast<float>(a_num / w_sum), -1.0f, 1.0f);
  }
}

std::vector<float> EmotionService::project_to_emotion_subspace(const EmotionBank& bank,
                                                               const std::vector<float>& residual) {
  const int H = bank.hidden_dim;
  if (H <= 0 || static_cast<int>(residual.size()) != H || bank.basis_rank <= 0) {
    return residual;
  }
  std::vector<float> proj(static_cast<std::size_t>(H), 0.0f);
  for (int k = 0; k < bank.basis_rank; ++k) {
    const float* b = bank.ortho_basis.data() + static_cast<std::size_t>(k) * H;
    const double coeff = vec_dot(residual.data(), b, H);
    for (int h = 0; h < H; ++h) proj[static_cast<std::size_t>(h)] += static_cast<float>(coeff * b[h]);
  }
  const double p_norm = vec_norm(proj.data(), H);
  if (p_norm < 1e-8) return residual;
  normalize_unit_l2(proj);
  return proj;
}

std::vector<float> EmotionService::synthesize_from_weights(const EmotionBank& bank,
                                                           const std::vector<float>& weights) {
  const int H = bank.hidden_dim;
  if (H <= 0 || static_cast<int>(bank.emotions.size()) != kNumCoreEmotions) return {};
  std::vector<float> out(static_cast<std::size_t>(H), 0.0f);
  const int n = std::min<int>(kNumCoreEmotions, static_cast<int>(weights.size()));
  for (int i = 0; i < n; ++i) {
    const float w = weights[static_cast<std::size_t>(i)];
    if (std::fabs(w) < 1e-6f) continue;
    const auto& u = bank.emotions[static_cast<std::size_t>(i)].unit_vector;
    if (static_cast<int>(u.size()) != H) continue;
    for (int h = 0; h < H; ++h) out[static_cast<std::size_t>(h)] += w * u[static_cast<std::size_t>(h)];
  }
  normalize_unit_l2(out);
  return out;
}

bool EmotionService::save_bank_atomic(const std::filesystem::path& path, const EmotionBank& bank) {
  try {
    std::filesystem::create_directories(path.parent_path());
    json j;
    j["format"] = "autobrane.emotion_bank.v1";
    j["model_key"] = bank.model_key;
    j["model_family"] = bank.model_family;
    j["hidden_dim"] = bank.hidden_dim;
    j["num_layers"] = bank.num_layers;
    j["layer"] = bank.layer;
    j["tap_index"] = bank.tap_index;
    j["neutral_pcs_removed"] = bank.neutral_pcs_removed;
    j["typical_residual_norm"] = bank.typical_residual_norm;
    j["calibrate_ms"] = bank.calibrate_ms;
    j["calibrated_at"] = bank.calibrated_at;
    j["cosine_matrix"] = bank.cosine_matrix;
    json arr = json::array();
    for (const auto& e : bank.emotions) {
      arr.push_back({
          {"slug", e.slug},
          {"label", e.label},
          {"cluster", e.cluster},
          {"color_hex", e.color_hex},
          {"nominal_valence", e.nominal_valence},
          {"nominal_arousal", e.nominal_arousal},
          {"pca_valence", e.pca_valence},
          {"pca_arousal", e.pca_arousal},
          {"neutral_cos_mean", e.neutral_cos_mean},
          {"neutral_cos_std", e.neutral_cos_std},
          {"snr", e.snr},
          {"top_tokens", e.top_tokens},
          {"bottom_tokens", e.bottom_tokens},
          {"vector_b64", encode_f32_b64(e.unit_vector)},
      });
    }
    j["emotions"] = std::move(arr);

    const auto tmp = path.string() + ".tmp";
    {
      std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
      if (!ofs) return false;
      ofs << j.dump(2, ' ', false, json::error_handler_t::replace);
      if (!ofs.good()) return false;
    }
    std::filesystem::rename(tmp, path);
    return true;
  } catch (...) {
    return false;
  }
}

bool EmotionService::load_bank_file(const std::filesystem::path& path, EmotionBank& out) {
  try {
    std::ifstream ifs(path);
    if (!ifs) return false;
    const json j = json::parse(ifs);
    if (!j.is_object() || !j.contains("emotions") || !j["emotions"].is_array()) return false;
    if (static_cast<int>(j["emotions"].size()) != kNumCoreEmotions) return false;

    EmotionBank b;
    b.model_key = j.value("model_key", path.stem().string());
    b.model_family = j.value("model_family", "");
    b.hidden_dim = j.value("hidden_dim", 0);
    b.num_layers = j.value("num_layers", 0);
    b.layer = j.value("layer", -1);
    b.tap_index = j.value("tap_index", -1);
    b.neutral_pcs_removed = j.value("neutral_pcs_removed", 0);
    b.typical_residual_norm = j.value("typical_residual_norm", 1.0f);
    b.calibrate_ms = j.value("calibrate_ms", 0.0);
    b.calibrated_at = j.value("calibrated_at", "");
    if (j.contains("cosine_matrix") && j["cosine_matrix"].is_array()) {
      b.cosine_matrix = j["cosine_matrix"].get<std::vector<float>>();
    }
    b.emotions.reserve(kNumCoreEmotions);
    for (const auto& ej : j["emotions"]) {
      EmotionVectorRecord r;
      r.slug = ej.value("slug", "");
      r.label = ej.value("label", r.slug);
      r.cluster = ej.value("cluster", "");
      r.color_hex = ej.value("color_hex", "#888888");
      r.nominal_valence = ej.value("nominal_valence", 0.0f);
      r.nominal_arousal = ej.value("nominal_arousal", 0.0f);
      r.pca_valence = ej.value("pca_valence", 0.0f);
      r.pca_arousal = ej.value("pca_arousal", 0.0f);
      r.neutral_cos_mean = ej.value("neutral_cos_mean", 0.0f);
      r.neutral_cos_std = ej.value("neutral_cos_std", 0.05f);
      r.snr = ej.value("snr", 0.0f);
      if (ej.contains("top_tokens") && ej["top_tokens"].is_array()) {
        r.top_tokens = ej["top_tokens"].get<std::vector<std::string>>();
      }
      if (ej.contains("bottom_tokens") && ej["bottom_tokens"].is_array()) {
        r.bottom_tokens = ej["bottom_tokens"].get<std::vector<std::string>>();
      }
      if (ej.contains("vector_b64") && ej["vector_b64"].is_string()) {
        r.unit_vector = decode_f32_b64(ej["vector_b64"].get<std::string>());
      }
      if (b.hidden_dim <= 0 && !r.unit_vector.empty()) {
        b.hidden_dim = static_cast<int>(r.unit_vector.size());
      }
      if (static_cast<int>(r.unit_vector.size()) != b.hidden_dim || b.hidden_dim <= 0) {
        return false;
      }
      normalize_unit_l2(r.unit_vector);
      b.emotions.push_back(std::move(r));
    }
    rebuild_ortho_basis(b);
    out = std::move(b);
    return true;
  } catch (...) {
    return false;
  }
}

void EmotionService::load_dir(const std::filesystem::path& dir) {
  std::error_code ec;
  if (!std::filesystem::exists(dir, ec) || !std::filesystem::is_directory(dir, ec)) return;
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    if (!entry.is_regular_file()) continue;
    if (entry.path().extension() != ".json") continue;
    EmotionBank b;
    if (load_bank_file(entry.path(), b) && !b.model_key.empty()) {
      std::lock_guard<std::mutex> lk(mu_);
      banks_[b.model_key] = std::move(b);
    }
  }
}

bool EmotionService::has_bank(const std::string& model_key) const {
  std::lock_guard<std::mutex> lk(mu_);
  return banks_.find(model_key) != banks_.end();
}

bool EmotionService::get_bank(const std::string& model_key, EmotionBank& out) const {
  std::lock_guard<std::mutex> lk(mu_);
  const auto it = banks_.find(model_key);
  if (it == banks_.end()) return false;
  out = it->second;
  return true;
}

nlohmann::json EmotionService::bank_to_json(const std::string& model_key, const ModelInfo* mi,
                                            bool include_vectors) const {
  EmotionBank b;
  const bool calibrated = get_bank(model_key, b);

  bool selfie_ok = true;
  std::string selfie_reason;
  if (mi) {
    selfie_ok = is_selfie_applicable(*mi, &selfie_reason);
  } else if (calibrated && b.model_family == "daughter") {
    selfie_ok = false;
    selfie_reason =
        "Daughter (EIM-1) uses a classical Chinese character poetry vocabulary; English SelfIE "
        "emotion self-identification prompts are not applicable.";
  }

  json out;
  out["ok"] = true;
  out["model"] = model_key;
  out["calibrated"] = calibrated;
  out["selfie_applicable"] = selfie_ok;
  out["selfie_reason"] = selfie_reason;
  out["num_emotions"] = kNumCoreEmotions;

  if (!calibrated) {
    const auto& axes = core_axes();
    json arr = json::array();
    for (const auto& ax : axes) {
      arr.push_back({
          {"slug", ax.slug},
          {"label", ax.label},
          {"cluster", ax.cluster},
          {"color_hex", ax.color_hex},
          {"nominal_valence", ax.nominal_valence},
          {"nominal_arousal", ax.nominal_arousal},
          {"pca_valence", ax.nominal_valence},
          {"pca_arousal", ax.nominal_arousal},
          {"neutral_cos_mean", 0.0},
          {"neutral_cos_std", 0.05},
          {"snr", 0.0},
          {"top_tokens", json::array()},
          {"bottom_tokens", json::array()},
      });
    }
    out["emotions"] = std::move(arr);
    if (mi) {
      const auto [rec_layer, rec_tap] = choose_emotion_layer(*mi, -1);
      out["recommended_layer"] = rec_layer;
      out["recommended_tap_index"] = rec_tap;
      out["hidden_dim"] = mi->hidden_dim;
      out["num_layers"] = mi->num_layers;
    }
    return out;
  }

  out["model_family"] = b.model_family;
  out["hidden_dim"] = b.hidden_dim;
  out["num_layers"] = b.num_layers;
  out["layer"] = b.layer;
  out["tap_index"] = b.tap_index;
  out["neutral_pcs_removed"] = b.neutral_pcs_removed;
  out["typical_residual_norm"] = b.typical_residual_norm;
  out["calibrate_ms"] = b.calibrate_ms;
  out["calibrated_at"] = b.calibrated_at;
  out["cosine_matrix"] = b.cosine_matrix;

  json arr = json::array();
  for (const auto& e : b.emotions) {
    json ej = {
        {"slug", e.slug},
        {"label", e.label},
        {"cluster", e.cluster},
        {"color_hex", e.color_hex},
        {"nominal_valence", e.nominal_valence},
        {"nominal_arousal", e.nominal_arousal},
        {"pca_valence", e.pca_valence},
        {"pca_arousal", e.pca_arousal},
        {"neutral_cos_mean", e.neutral_cos_mean},
        {"neutral_cos_std", e.neutral_cos_std},
        {"snr", e.snr},
        {"top_tokens", e.top_tokens},
        {"bottom_tokens", e.bottom_tokens},
    };
    if (include_vectors) {
      ej["vector_b64"] = encode_f32_b64(e.unit_vector);
    }
    arr.push_back(std::move(ej));
  }
  out["emotions"] = std::move(arr);
  return out;
}

EmotionBank EmotionService::calibrate(ModelBackend& backend, const std::string& model_key,
                                      const std::filesystem::path& save_dir, int layer_override,
                                      bool denoise_neutral_pca) {
  const auto t0 = std::chrono::steady_clock::now();
  const ModelInfo mi = backend.info();
  const auto [layer, tap_idx] = choose_emotion_layer(mi, layer_override);

  const auto& axes = core_axes();
  const auto& stories = emotion_story_corpus();
  const auto& neutrals = neutral_control_corpus();
  constexpr int kStoriesPerEmo = 5;
  const int n_story_total = kNumCoreEmotions * kStoriesPerEmo;
  const int n_neutral = static_cast<int>(neutrals.size());

  ResidualExtractReq er;
  er.prompts.reserve(static_cast<std::size_t>(n_story_total + n_neutral));
  for (int e = 0; e < kNumCoreEmotions; ++e) {
    for (int s = 0; s < kStoriesPerEmo; ++s) {
      er.prompts.emplace_back(stories[static_cast<std::size_t>(e)][static_cast<std::size_t>(s)]);
    }
  }
  for (int i = 0; i < n_neutral; ++i) {
    er.prompts.emplace_back(neutrals[static_cast<std::size_t>(i)]);
  }
  er.layers = {layer};
  er.pool = "mean";
  er.readout = "final";

  const ResidualBatch batch = backend.extract_residuals(er);
  const int H = batch.hidden_dim;
  if (H <= 0 || batch.num_layers <= 0 || batch.num_items < n_story_total + n_neutral) {
    throw std::runtime_error("EmotionService::calibrate: extract_residuals returned insufficient data");
  }

  const std::size_t stride = static_cast<std::size_t>(batch.num_layers) * static_cast<std::size_t>(H);
  auto row_ptr = [&](int idx) -> const float* {
    return batch.data.data() + static_cast<std::size_t>(idx) * stride;
  };

  // 1. Per-emotion mean residual and grand mean across emotions
  std::vector<std::vector<double>> emo_means(kNumCoreEmotions, std::vector<double>(H, 0.0));
  std::vector<double> grand_mean(H, 0.0);
  double norm_accum = 0.0;
  for (int e = 0; e < kNumCoreEmotions; ++e) {
    for (int s = 0; s < kStoriesPerEmo; ++s) {
      const float* r = row_ptr(e * kStoriesPerEmo + s);
      norm_accum += vec_norm(r, H);
      for (int h = 0; h < H; ++h) emo_means[e][h] += static_cast<double>(r[h]);
    }
    for (int h = 0; h < H; ++h) {
      emo_means[e][h] /= static_cast<double>(kStoriesPerEmo);
      grand_mean[h] += emo_means[e][h];
    }
  }
  for (int h = 0; h < H; ++h) grand_mean[h] /= static_cast<double>(kNumCoreEmotions);

  std::vector<std::vector<float>> vecs(kNumCoreEmotions, std::vector<float>(H, 0.0f));
  for (int e = 0; e < kNumCoreEmotions; ++e) {
    for (int h = 0; h < H; ++h) {
      vecs[e][h] = static_cast<float>(emo_means[e][h] - grand_mean[h]);
    }
  }

  // 2. Neutral-baseline PCA denoising (Paper Part 1: project out top PCs explaining >=50% neutral variance)
  int pcs_removed = 0;
  if (denoise_neutral_pca && n_neutral >= 3) {
    std::vector<double> neu_mean(H, 0.0);
    for (int i = 0; i < n_neutral; ++i) {
      const float* r = row_ptr(n_story_total + i);
      for (int h = 0; h < H; ++h) neu_mean[h] += static_cast<double>(r[h]);
    }
    for (int h = 0; h < H; ++h) neu_mean[h] /= static_cast<double>(n_neutral);

    std::vector<std::vector<float>> X_neu(static_cast<std::size_t>(n_neutral), std::vector<float>(H, 0.0f));
    for (int i = 0; i < n_neutral; ++i) {
      const float* r = row_ptr(n_story_total + i);
      for (int h = 0; h < H; ++h) X_neu[i][h] = static_cast<float>(r[h] - neu_mean[h]);
    }

    std::vector<double> gram(static_cast<std::size_t>(n_neutral * n_neutral), 0.0);
    double total_var = 0.0;
    for (int i = 0; i < n_neutral; ++i) {
      for (int j = i; j < n_neutral; ++j) {
        const double d = vec_dot(X_neu[i].data(), X_neu[j].data(), H);
        gram[static_cast<std::size_t>(i * n_neutral + j)] = d;
        gram[static_cast<std::size_t>(j * n_neutral + i)] = d;
        if (i == j) total_var += std::max(0.0, d);
      }
    }

    if (total_var > 1e-10) {
      std::vector<double> evals, evecs;
      jacobi_eigen_sym(n_neutral, gram, evals, evecs);

      std::vector<std::vector<float>> neu_basis;
      double cum_var = 0.0;
      const int max_pcs = std::min(n_neutral - 1, 8);
      for (int k = 0; k < max_pcs; ++k) {
        const double lam = evals[static_cast<std::size_t>(k)];
        if (lam <= 1e-8) break;
        std::vector<float> u(static_cast<std::size_t>(H), 0.0f);
        for (int i = 0; i < n_neutral; ++i) {
          const double q = evecs[static_cast<std::size_t>(i * n_neutral + k)];
          for (int h = 0; h < H; ++h) u[h] += static_cast<float>(q * X_neu[i][h]);
        }
        // Re-orthogonalize against earlier PCs
        for (const auto& prev : neu_basis) {
          const double proj = vec_dot(u.data(), prev.data(), H);
          for (int h = 0; h < H; ++h) u[h] -= static_cast<float>(proj * prev[h]);
        }
        const double un = vec_norm(u.data(), H);
        if (un <= 1e-8) continue;
        for (float& x : u) x = static_cast<float>(x / un);
        neu_basis.push_back(std::move(u));
        cum_var += lam;
        ++pcs_removed;
        if (cum_var >= 0.50 * total_var) break;
      }

      // Project neutral confound subspace out of every emotion vector (preserving non-degenerate norm)
      for (int e = 0; e < kNumCoreEmotions; ++e) {
        std::vector<float> cleaned = vecs[e];
        for (const auto& u : neu_basis) {
          const double d = vec_dot(cleaned.data(), u.data(), H);
          for (int h = 0; h < H; ++h) cleaned[h] -= static_cast<float>(d * u[h]);
        }
        if (vec_norm(cleaned.data(), H) > 1e-5) {
          vecs[e] = std::move(cleaned);
        }
      }
    }
  }

  for (int e = 0; e < kNumCoreEmotions; ++e) normalize_unit_l2(vecs[e]);

  // 3. Build bank + baseline stats (neutral mean/std + story separation SNR)
  EmotionBank bank;
  bank.model_key = model_key;
  bank.model_family = mi.family;
  bank.hidden_dim = H;
  bank.num_layers = mi.num_layers;
  bank.layer = layer;
  bank.tap_index = tap_idx;
  bank.neutral_pcs_removed = pcs_removed;
  bank.typical_residual_norm = static_cast<float>(norm_accum / std::max(1, n_story_total));
  bank.calibrated_at = utc_now_iso8601();
  bank.emotions.resize(kNumCoreEmotions);

  for (int e = 0; e < kNumCoreEmotions; ++e) {
    EmotionVectorRecord rec;
    rec.slug = axes[e].slug;
    rec.label = axes[e].label;
    rec.cluster = axes[e].cluster;
    rec.color_hex = axes[e].color_hex;
    rec.nominal_valence = axes[e].nominal_valence;
    rec.nominal_arousal = axes[e].nominal_arousal;
    rec.unit_vector = vecs[e];

    // Neutral baseline cosine distribution
    double nm = 0.0;
    std::vector<double> ncos(static_cast<std::size_t>(n_neutral), 0.0);
    for (int i = 0; i < n_neutral; ++i) {
      const float* r = row_ptr(n_story_total + i);
      const double rn = vec_norm(r, H);
      const double c = (rn > 1e-12) ? (vec_dot(r, vecs[e].data(), H) / rn) : 0.0;
      ncos[i] = c;
      nm += c;
    }
    nm /= std::max(1, n_neutral);
    double nvar = 0.0;
    for (double c : ncos) nvar += (c - nm) * (c - nm);
    nvar /= std::max(1, n_neutral);
    rec.neutral_cos_mean = static_cast<float>(nm);
    rec.neutral_cos_std = static_cast<float>(std::max(0.015, std::sqrt(nvar)));

    // Positive stories mean cosine vs neutral (separation SNR)
    double pm = 0.0;
    for (int s = 0; s < kStoriesPerEmo; ++s) {
      const float* r = row_ptr(e * kStoriesPerEmo + s);
      const double rn = vec_norm(r, H);
      pm += (rn > 1e-12) ? (vec_dot(r, vecs[e].data(), H) / rn) : 0.0;
    }
    pm /= kStoriesPerEmo;
    rec.snr = static_cast<float>((pm - nm) / rec.neutral_cos_std);

    bank.emotions[e] = std::move(rec);
  }

  // 4. Pairwise 12x12 cosine similarity matrix & empirical 2D Valence/Arousal PCA
  bank.cosine_matrix.assign(kNumCoreEmotions * kNumCoreEmotions, 0.0f);
  std::vector<double> vmean(H, 0.0);
  for (int i = 0; i < kNumCoreEmotions; ++i) {
    for (int h = 0; h < H; ++h) vmean[h] += bank.emotions[i].unit_vector[h];
    for (int j = 0; j < kNumCoreEmotions; ++j) {
      bank.cosine_matrix[static_cast<std::size_t>(i * kNumCoreEmotions + j)] = static_cast<float>(
          vec_dot(bank.emotions[i].unit_vector.data(), bank.emotions[j].unit_vector.data(), H));
    }
  }
  for (int h = 0; h < H; ++h) vmean[h] /= kNumCoreEmotions;

  std::vector<std::vector<float>> vc(kNumCoreEmotions, std::vector<float>(H, 0.0f));
  for (int i = 0; i < kNumCoreEmotions; ++i) {
    for (int h = 0; h < H; ++h) vc[i][h] = static_cast<float>(bank.emotions[i].unit_vector[h] - vmean[h]);
  }
  std::vector<double> g12(kNumCoreEmotions * kNumCoreEmotions, 0.0);
  for (int i = 0; i < kNumCoreEmotions; ++i) {
    for (int j = i; j < kNumCoreEmotions; ++j) {
      const double d = vec_dot(vc[i].data(), vc[j].data(), H);
      g12[static_cast<std::size_t>(i * kNumCoreEmotions + j)] = d;
      g12[static_cast<std::size_t>(j * kNumCoreEmotions + i)] = d;
    }
  }
  std::vector<double> ev12, evec12;
  jacobi_eigen_sym(kNumCoreEmotions, g12, ev12, evec12);
  if (ev12.size() >= 2) {
    double max_p1 = 1e-6, max_p2 = 1e-6;
    std::array<double, kNumCoreEmotions> p1{}, p2{};
    for (int i = 0; i < kNumCoreEmotions; ++i) {
      p1[i] = evec12[static_cast<std::size_t>(i * kNumCoreEmotions + 0)] * std::sqrt(std::max(0.0, ev12[0]));
      p2[i] = evec12[static_cast<std::size_t>(i * kNumCoreEmotions + 1)] * std::sqrt(std::max(0.0, ev12[1]));
      max_p1 = std::max(max_p1, std::fabs(p1[i]));
      max_p2 = std::max(max_p2, std::fabs(p2[i]));
    }
    // Sign-align PC1 with positive valence and PC2 with high arousal
    double corr_v = 0.0, corr_a = 0.0;
    for (int i = 0; i < kNumCoreEmotions; ++i) {
      corr_v += p1[i] * axes[i].nominal_valence;
      corr_a += p2[i] * axes[i].nominal_arousal;
    }
    const double sv = (corr_v < 0.0) ? -1.0 : 1.0;
    const double sa = (corr_a < 0.0) ? -1.0 : 1.0;
    for (int i = 0; i < kNumCoreEmotions; ++i) {
      bank.emotions[i].pca_valence = static_cast<float>(sv * p1[i] / max_p1);
      bank.emotions[i].pca_arousal = static_cast<float>(sa * p2[i] / max_p2);
    }
  }

  // 5. Paper Table 1: Direct logit-lens top-5 promoted & bottom-5 suppressed tokens per emotion
  try {
    std::vector<float> stacked(static_cast<std::size_t>(kNumCoreEmotions) * H, 0.0f);
    for (int e = 0; e < kNumCoreEmotions; ++e) {
      std::memcpy(stacked.data() + static_cast<std::size_t>(e) * H,
                  bank.emotions[e].unit_vector.data(),
                  static_cast<std::size_t>(H) * sizeof(float));
    }
    const auto logits = backend.project_residuals_to_logits(stacked, kNumCoreEmotions);
    const int V = (!logits.empty() && logits.size() % kNumCoreEmotions == 0)
                      ? static_cast<int>(logits.size() / kNumCoreEmotions)
                      : 0;
    if (V > 0) {
      for (int e = 0; e < kNumCoreEmotions; ++e) {
        const float* row = logits.data() + static_cast<std::size_t>(e) * V;
        std::vector<std::pair<float, int32_t>> hi, lo;
        hi.reserve(32);
        lo.reserve(32);
        for (int v = 0; v < V; ++v) {
          const float val = row[v];
          if (!std::isfinite(val)) continue;
          if (hi.size() < 24 || val > hi.back().first) {
            hi.emplace_back(val, v);
            std::sort(hi.begin(), hi.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            if (hi.size() > 24) hi.pop_back();
          }
          if (lo.size() < 24 || val < lo.back().first) {
            lo.emplace_back(val, v);
            std::sort(lo.begin(), lo.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            if (lo.size() > 24) lo.pop_back();
          }
        }
        auto collect_clean = [&](const std::vector<std::pair<float, int32_t>>& pairs,
                                 std::vector<std::string>& dst) {
          for (const auto& [sc, tid] : pairs) {
            (void)sc;
            const std::string t = clean_piece(backend.decode_token_text(tid));
            if (t.size() < 2) continue;
            bool has_alpha = false;
            for (unsigned char ch : t) {
              if (std::isalpha(ch)) {
                has_alpha = true;
                break;
              }
            }
            if (!has_alpha) continue;
            const std::string tl = to_lower_ascii(t);
            bool dup = false;
            for (const auto& prev : dst) {
              if (to_lower_ascii(prev) == tl) {
                dup = true;
                break;
              }
            }
            if (!dup) {
              dst.push_back(t);
              if (dst.size() >= 5) break;
            }
          }
        };
        collect_clean(hi, bank.emotions[e].top_tokens);
        collect_clean(lo, bank.emotions[e].bottom_tokens);
      }
    }
  } catch (...) {
    // Logit-lens decoration is optional; never fail calibration if a backend lacks direct lm_head hook.
  }

  rebuild_ortho_basis(bank);
  bank.calibrate_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  {
    std::lock_guard<std::mutex> lk(mu_);
    banks_[model_key] = bank;
  }
  if (!save_dir.empty()) {
    save_bank_atomic(save_dir / (model_key + ".json"), bank);
  }
  return bank;
}

EmotionProbeResult EmotionService::probe_text(ModelBackend& backend, const std::string& model_key,
                                              const std::string& text, bool cache_tokens) {
  const auto t0 = std::chrono::steady_clock::now();
  EmotionBank bank;
  if (!get_bank(model_key, bank)) {
    throw std::runtime_error("Emotion bank is not calibrated for model '" + model_key +
                             "'. Run POST /v1/emotions/calibrate first.");
  }
  if (text.empty()) {
    throw std::invalid_argument("EmotionService::probe_text: text is empty");
  }

  ResidualExtractReq er;
  er.prompts = {text};
  er.layers = {bank.layer};
  er.pool = "all_tokens";
  er.readout = "final";

  const ResidualBatch batch = backend.extract_residuals(er);
  const int H = batch.hidden_dim;
  const int T = batch.num_items;
  if (T <= 0 || H != bank.hidden_dim || batch.num_layers <= 0) {
    throw std::runtime_error("EmotionService::probe_text: residual dimension or token count mismatch");
  }

  EmotionProbeResult res;
  res.model_key = model_key;
  res.layer = bank.layer;
  res.tap_index = bank.tap_index;
  res.num_tokens = T;
  res.token_ids = batch.token_ids;
  res.token_texts = batch.token_texts;
  if (static_cast<int>(res.token_texts.size()) < T) {
    res.token_texts.resize(static_cast<std::size_t>(T));
    for (int t = 0; t < T; ++t) {
      if (t < static_cast<int>(res.token_ids.size())) {
        res.token_texts[t] = backend.decode_token_text(res.token_ids[t]);
      }
      if (res.token_texts[t].empty()) res.token_texts[t] = "#" + std::to_string(t);
    }
  }

  res.per_token_cos.resize(static_cast<std::size_t>(T) * kNumCoreEmotions, 0.0f);
  res.per_token_z.resize(static_cast<std::size_t>(T) * kNumCoreEmotions, 0.0f);
  res.mean_cos.fill(0.0f);
  res.mean_z.fill(0.0f);
  res.peak_cos.fill(-1e9f);

  const std::size_t stride = static_cast<std::size_t>(batch.num_layers) * static_cast<std::size_t>(H);
  CachedProbe cache;
  if (cache_tokens) {
    cache.hidden_dim = H;
    cache.num_tokens = T;
    cache.token_texts = res.token_texts;
    cache.token_residuals.resize(static_cast<std::size_t>(T) * H);
  }

  for (int t = 0; t < T; ++t) {
    const float* r = batch.data.data() + static_cast<std::size_t>(t) * stride;
    if (cache_tokens) {
      std::memcpy(cache.token_residuals.data() + static_cast<std::size_t>(t) * H, r,
                  static_cast<std::size_t>(H) * sizeof(float));
    }
    std::array<float, kNumCoreEmotions> c{}, z{};
    float tv = 0.0f, ta = 0.0f;
    int tdom = 0;
    project_residual(bank, r, c, z, tv, ta, tdom);
    for (int e = 0; e < kNumCoreEmotions; ++e) {
      res.per_token_cos[static_cast<std::size_t>(t) * kNumCoreEmotions + e] = c[e];
      res.per_token_z[static_cast<std::size_t>(t) * kNumCoreEmotions + e] = z[e];
      res.mean_cos[e] += c[e];
      res.mean_z[e] += z[e];
      if (c[e] > res.peak_cos[e]) res.peak_cos[e] = c[e];
    }
    if (t == T - 1) {
      res.last_cos = c;
      res.last_z = z;
      res.valence = tv;
      res.arousal = ta;
      res.dominant_idx = tdom;
      res.dominant_slug = bank.emotions[static_cast<std::size_t>(tdom)].slug;
      res.dominant_label = bank.emotions[static_cast<std::size_t>(tdom)].label;
      res.last_residual.assign(r, r + H);
    }
  }
  for (int e = 0; e < kNumCoreEmotions; ++e) {
    res.mean_cos[e] /= static_cast<float>(T);
    res.mean_z[e] /= static_cast<float>(T);
  }

  if (cache_tokens) {
    std::lock_guard<std::mutex> lk(mu_);
    last_probes_[model_key] = std::move(cache);
  }

  res.elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return res;
}

EmotionSelfIEResult EmotionService::run_selfie(ModelBackend& backend, const std::string& model_key,
                                               const EmotionSelfIEReq& req) const {
  const auto t0 = std::chrono::steady_clock::now();
  const ModelInfo mi = backend.info();

  EmotionSelfIEResult out;
  out.model_key = model_key;
  out.prompt_style = req.prompt_style.empty() ? "affect_fewshot" : req.prompt_style;
  out.source_mode = req.source_mode.empty() ? "full" : req.source_mode;

  std::string reason;
  if (!is_selfie_applicable(mi, &reason) && !req.force) {
    out.applicable = false;
    out.inapplicable_reason = reason;
    return out;
  }

  EmotionBank bank;
  const bool has_b = get_bank(model_key, bank);
  const int H = mi.hidden_dim;

  // Resolve target residual vector [H]
  std::vector<float> target_vec;
  if (!req.residual.empty()) {
    if (static_cast<int>(req.residual.size()) != H) {
      throw std::invalid_argument("EmotionService::run_selfie: residual dimension mismatch");
    }
    target_vec = req.residual;
    out.source_label = "live residual";
  } else if (req.token_index >= 0) {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = last_probes_.find(model_key);
    if (it == last_probes_.end() || req.token_index >= it->second.num_tokens ||
        it->second.hidden_dim != H) {
      throw std::invalid_argument("EmotionService::run_selfie: token_index out of range or no cached probe");
    }
    const float* r = it->second.token_residuals.data() + static_cast<std::size_t>(req.token_index) * H;
    target_vec.assign(r, r + H);
    out.source_label = "token #" + std::to_string(req.token_index) + " (" +
                       it->second.token_texts[static_cast<std::size_t>(req.token_index)] + ")";
  } else if (!req.emotion_slug.empty()) {
    if (!has_b) {
      throw std::runtime_error("Emotion bank not calibrated; cannot SelfIE a named emotion vector");
    }
    const std::string want = to_lower_ascii(req.emotion_slug);
    for (const auto& e : bank.emotions) {
      if (to_lower_ascii(e.slug) == want || to_lower_ascii(e.label) == want) {
        target_vec = e.unit_vector;
        out.source_label = "emotion spoke: " + e.label;
        out.source_mode = "synthetic";
        break;
      }
    }
    if (target_vec.empty()) {
      throw std::invalid_argument("Unknown emotion slug '" + req.emotion_slug + "'");
    }
  } else if (!req.weights.empty()) {
    if (!has_b) {
      throw std::runtime_error("Emotion bank not calibrated; cannot synthesize starchart point");
    }
    target_vec = synthesize_from_weights(bank, req.weights);
    out.source_label = "starchart blend";
    out.source_mode = "synthetic";
  } else {
    // Default fallback: latest cached probed last-token residual
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = last_probes_.find(model_key);
    if (it != last_probes_.end() && it->second.num_tokens > 0 && it->second.hidden_dim == H) {
      const int last_t = it->second.num_tokens - 1;
      const float* r = it->second.token_residuals.data() + static_cast<std::size_t>(last_t) * H;
      target_vec.assign(r, r + H);
      out.source_label = "probed last token (" + it->second.token_texts[static_cast<std::size_t>(last_t)] + ")";
    } else {
      throw std::invalid_argument(
          "EmotionService::run_selfie: provide residual, token_index, emotion, or weights");
    }
  }

  // Project onto starchart before normalizing/injecting
  if (has_b && bank.hidden_dim == H) {
    project_residual(bank, target_vec.data(), out.starchart_cos, out.starchart_z, out.valence,
                     out.arousal, out.dominant_idx);
    if (out.dominant_idx >= 0 && out.dominant_idx < kNumCoreEmotions) {
      out.dominant_slug = bank.emotions[static_cast<std::size_t>(out.dominant_idx)].slug;
      out.dominant_label = bank.emotions[static_cast<std::size_t>(out.dominant_idx)].label;
    }
  }

  std::vector<float> full_unit = target_vec;
  normalize_unit_l2(full_unit);
  std::vector<float> sub_unit =
      (has_b && bank.hidden_dim == H) ? project_to_emotion_subspace(bank, target_vec) : full_unit;

  const auto [prefix_txt, suffix_txt] = selfie_prompt_for_style(out.prompt_style);

  auto invoke_decode = [&](const std::vector<float>& vec) -> SelfIEResult {
    SelfIEReq sr;
    sr.residual = vec;
    sr.inject_layer = req.inject_layer;
    sr.max_tokens = std::clamp(req.max_tokens, 3, 24);
    sr.wait_lock = req.wait_lock;
    sr.prefix_override = prefix_txt;
    sr.suffix_override = suffix_txt;
    return backend.decode_peak(sr);
  };

  if (out.source_mode == "emotion_subspace") {
    const auto r = invoke_decode(sub_unit);
    out.verbalization = clean_piece(r.verbalization);
    out.subspace_verbalization = out.verbalization;
  } else if (out.source_mode == "both") {
    const auto r_full = invoke_decode(full_unit);
    const auto r_sub = invoke_decode(sub_unit);
    out.verbalization = clean_piece(r_full.verbalization);
    out.subspace_verbalization = clean_piece(r_sub.verbalization);
  } else {
    const auto r = invoke_decode(full_unit);
    out.verbalization = clean_piece(r.verbalization);
  }

  // Optional direct logit-lens top tokens on the injected vector
  try {
    const auto& vec_for_ll = (out.source_mode == "emotion_subspace") ? sub_unit : full_unit;
    const auto logits = backend.project_residuals_to_logits(vec_for_ll, 1);
    const int V = static_cast<int>(logits.size());
    if (V > 0) {
      std::vector<std::pair<float, int32_t>> hi;
      hi.reserve(24);
      for (int v = 0; v < V; ++v) {
        const float val = logits[v];
        if (!std::isfinite(val)) continue;
        if (hi.size() < 20 || val > hi.back().first) {
          hi.emplace_back(val, v);
          std::sort(hi.begin(), hi.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
          if (hi.size() > 20) hi.pop_back();
        }
      }
      for (const auto& [sc, tid] : hi) {
        (void)sc;
        const std::string tok = clean_piece(backend.decode_token_text(tid));
        if (tok.size() < 2) continue;
        bool has_alpha = false;
        for (unsigned char ch : tok) {
          if (std::isalpha(ch)) {
            has_alpha = true;
            break;
          }
        }
        if (!has_alpha) continue;
        const std::string tl = to_lower_ascii(tok);
        bool dup = false;
        for (const auto& prev : out.logit_lens_top) {
          if (to_lower_ascii(prev) == tl) {
            dup = true;
            break;
          }
        }
        if (!dup) {
          out.logit_lens_top.push_back(tok);
          if (out.logit_lens_top.size() >= 6) break;
        }
      }
    }
  } catch (...) {
  }

  // Probe-vs-SelfIE agreement check: scan verbalization(s) for top-3 starchart emotions / synonyms
  const std::string hay =
      to_lower_ascii(out.verbalization + " " + out.subspace_verbalization);
  const auto& axes = core_axes();
  if (has_b) {
    std::array<int, kNumCoreEmotions> rank_idx{};
    std::iota(rank_idx.begin(), rank_idx.end(), 0);
    std::sort(rank_idx.begin(), rank_idx.end(), [&](int a, int b) {
      return out.starchart_z[static_cast<std::size_t>(a)] > out.starchart_z[static_cast<std::size_t>(b)];
    });
    for (int e = 0; e < kNumCoreEmotions; ++e) {
      for (const auto& syn : axes[e].synonyms) {
        if (hay.find(syn) != std::string::npos) {
          out.matched_emotions.push_back(axes[e].slug);
          break;
        }
      }
    }
    for (int r = 0; r < 3; ++r) {
      const std::string& top_slug = axes[rank_idx[static_cast<std::size_t>(r)]].slug;
      if (std::find(out.matched_emotions.begin(), out.matched_emotions.end(), top_slug) !=
          out.matched_emotions.end()) {
        out.probe_agreement = true;
        break;
      }
    }
  }

  out.latency_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return out;
}

bool EmotionService::get_emotion_direction(const std::string& model_key, const std::string& slug,
                                           std::vector<float>& out_dir,
                                           EmotionVectorRecord* out_meta, int* out_layer,
                                           int* out_num_layers) const {
  EmotionBank bank;
  if (!get_bank(model_key, bank)) return false;
  const std::string want = to_lower_ascii(slug);
  for (const auto& e : bank.emotions) {
    if (to_lower_ascii(e.slug) == want || to_lower_ascii(e.label) == want) {
      out_dir = e.unit_vector;
      if (out_meta) *out_meta = e;
      if (out_layer) *out_layer = bank.layer;
      if (out_num_layers) *out_num_layers = bank.num_layers;
      return true;
    }
  }
  return false;
}

}  // namespace autobrane
