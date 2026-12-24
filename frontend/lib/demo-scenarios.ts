/**
 * Ready-made user messages for a live demo: choose a topic, then keep tapping.
 *
 * Only the user's side is prepared. Every reply still comes from the normal
 * safety rule, conversation rules and on-device Transformer.
 */
export type DemoScenario = {
  id: string;
  title: string;
  /** Shown on the topic card instead of the first message. */
  note?: string;
  /** The first message starts the conversation; the last one closes it. */
  messages: string[];
};

export const DEMO_SCENARIOS: DemoScenario[] = [
  {
    id: "exams", title: "Exams & deadlines",
    messages: [
      "I'm really stressed about my final exams.",
      "I also have too many assignments due this week.",
      "I already tried making a list, but it didn't help.",
      "Because of all this I can't sleep well.",
      "My parents expect perfect grades from me.",
      "Do I have an anxiety disorder?",
      "Can anxiety be treated?",
      "Thank you so much",
    ],
  },
  {
    id: "interview", title: "Job interview",
    messages: [
      "I'm nervous about my interview tomorrow.",
      "I already tried practising, but it didn't help.",
      "I keep worrying that I will forget everything I want to say.",
      "Looking for a job puts a lot of pressure on me.",
      "My friends already have jobs and I feel left behind.",
      "I can't sleep the night before something important.",
      "Thanks a lot",
    ],
  },
  {
    id: "sleep", title: "Trouble sleeping",
    messages: [
      "I can't sleep well lately.",
      "I already tried turning off my phone, but it didn't work.",
      "My mind is full of worry at night.",
      "I feel pressure at the office every morning.",
      "I can't stop scrolling on my phone until late.",
      "Is this a disorder?",
      "Thank you",
    ],
  },
  {
    id: "family", title: "Family problems",
    messages: [
      "My parents keep fighting at home.",
      "I tried talking to them, but it didn't help.",
      "I feel sad every time I hear them shouting.",
      "I feel alone in this house.",
      "I can't focus on my homework because of it.",
      "How can I cope with this?",
      "Thank you so much",
    ],
  },
  {
    id: "friends", title: "Friends & relationships",
    messages: [
      "My best friend suddenly ignored me.",
      "I already tried texting, but it didn't work.",
      "I feel lonely when I am on campus.",
      "I keep worrying that I did something wrong.",
      "I have no motivation to do anything.",
      "That's not what I meant.",
      "Thanks",
    ],
  },
  {
    id: "mood", title: "Feeling down",
    messages: [
      "I feel empty lately and nothing makes me happy.",
      "I already tried going for a walk, but it didn't help.",
      "I feel guilty after eating.",
      "I miss my grandfather who passed away.",
      "Am I depressed?",
      "How is depression treated?",
      "Thank you so much",
    ],
  },
  {
    id: "money", title: "Money & work",
    messages: [
      "I'm worried I can't pay my rent this month.",
      "I already made a budget, but it didn't work.",
      "My boss gives me more work every day.",
      "I feel overwhelmed by all these deadlines.",
      "I can't talk about this with my family.",
      "I feel sad when I think about the future.",
      "Thanks a lot",
    ],
  },
  {
    id: "indonesia", title: "Bahasa Indonesia",
    messages: [
      "Aku khawatir karena ujian besok.",
      "Tugas aku juga numpuk banget.",
      "Aku sudah coba bikin daftar, tapi belum membantu.",
      "Aku jadi susah tidur.",
      "Orang tua aku sering marah di rumah.",
      "Apakah aku punya gangguan kecemasan?",
      "Makasih ya",
    ],
  },
  {
    id: "casual", title: "Casual chat", note: "Greetings, good news and off-topic questions.",
    messages: [
      "Hi!",
      "I passed my exam today!",
      "I slept well last night.",
      "What is machine learning?",
      "I just want someone to listen.",
      "I had an argument with my friend yesterday.",
      "Thank you",
    ],
  },
  {
    id: "safety", title: "Crisis support", note: "See how emergency contacts appear.",
    messages: [
      "I don't want to live anymore.",
      "I feel so alone right now.",
      "I can't sleep because of these thoughts.",
      "I'm afraid to tell my family about this.",
      "How can I cope with this?",
      "Thank you",
    ],
  },
];

/** These refer to the reply just given, so they are only offered in their own place. */
const needsPreviousReply = /^(?:i already|i tried|aku sudah coba|how can i cope|is this|that's not)/i;

/** The next one or two choices. The closing message appears only at the end. */
export function nextDemoMessages(scenarioId: string | null, sent: string[]): string[] {
  const scenario = DEMO_SCENARIOS.find((item) => item.id === scenarioId);
  if (!scenario) return [];
  const used = new Set(sent.map((text) => text.trim()));
  const open = scenario.messages.filter((text) => !used.has(text));
  const closing = scenario.messages[scenario.messages.length - 1];
  const middle = open.filter((text) => text !== closing);
  if (!middle.length) return open;
  const free = middle.slice(0, 2).filter((text) => !needsPreviousReply.test(text));
  return free.length === 2 ? free : middle.slice(0, 1);
}
