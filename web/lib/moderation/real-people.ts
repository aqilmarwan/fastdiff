/**
 * Real, named people a clip may not be made of (docs/video-launch-prompt.md,
 * 10.1): the heads of state and government of the largest countries and the
 * most-followed public figures, whose likeness is the likeliest to be faked.
 * A starting list, not a complete one -- the acceptable-use terms ban every
 * real person's likeness without consent, and reports catch what a list
 * cannot. Lower case, full names, words separated by single spaces.
 */

export const REAL_PEOPLE: readonly string[] = [
  // Heads of state and government, and their most-photographed predecessors.
  "donald trump", "joe biden", "kamala harris", "barack obama", "xi jinping", "vladimir putin", "volodymyr zelensky",
  "narendra modi", "keir starmer", "rishi sunak", "emmanuel macron", "olaf scholz", "friedrich merz", "giorgia meloni",
  "justin trudeau", "mark carney", "anthony albanese", "fumio kishida", "shigeru ishiba", "luiz inacio lula da silva",
  "lula da silva", "recep tayyip erdogan", "benjamin netanyahu", "mohammed bin salman", "kim jong un", "anwar ibrahim",
  "prabowo subianto", "claudia sheinbaum", "javier milei", "cyril ramaphosa", "king charles", "pope francis", "pope leo",
  // The most-followed public figures.
  "elon musk", "mark zuckerberg", "jeff bezos", "bill gates", "taylor swift", "beyonce", "rihanna", "selena gomez",
  "ariana grande", "kim kardashian", "kylie jenner", "kanye west", "justin bieber", "cristiano ronaldo", "lionel messi",
  "neymar", "lebron james", "dwayne johnson", "billie eilish", "lady gaga", "oprah winfrey", "emma watson", "scarlett johansson",
  "tom cruise", "zendaya", "jennifer lopez", "shakira", "drake", "bad bunny", "mrbeast", "jimmy donaldson",
];
