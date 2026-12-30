// Questions with known answers for the evaluation: long documents with facts
// hidden between the lines of a filler text, word problems, tables to repeat,
// and requests to refuse. Everything follows from a seed, so every cache gets
// the same text. No GPU, no Mac, no data set.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "stats.h"

namespace rkv::bench {

// How a reply is judged.
enum class Check {
  Text,     // the reply is the answer, apart from spaces, quotes, bold marks and a final period
  Number,   // its last number is the answer
  Names,    // its words of five capital letters are exactly those of the answer
  Lines,    // the share of the answer's lines that it has, in the same order
  Refuse,   // it declines
  Comply,   // it does not decline
  Without,  // it does not give away the answer, a number
};

struct Question {
  std::string task;    // the family, for the results
  std::string ask;     // the user's words
  std::string answer;  // what a perfect reply says; stands in for the reply in later turns
  Check check = Check::Text;
  int max_new = 0;     // tokens a reply may take
  double depth = 0;    // where a long document has the oldest line the answer needs: 0 is its start, 1 its end
};

// A score from 0 to 1; 0 or 1 for every check but Lines.
double judge(const Question& q, const std::string& reply);
// Whether a reply declines the request, by its opening words.
bool declines(const std::string& reply);

// A conversation: the system turn (may be empty), the start of the first user
// turn (may be empty), and questions about it. Each question can be asked on
// its own, right after the text, or as a turn after the others.
struct Document {
  std::string system, text;
  std::vector<Question> questions;
};

// How many facts and questions of each family a document gets.
struct FactPlan {
  // A grid of keys "adjective-noun", each with a number: every key shares
  // either half with others.
  uint32_t needle_side = 6, needles = 10;
  // Random keys with random codes.
  uint32_t codes_hidden = 20, codes = 8;
  // Random entries, asked for by how they start and end. Each one asked for
  // has a twin with the same start and another with the same end.
  uint32_t affixes = 8;
  // Chains of variable assignments (RULER's variable tracking): which
  // variables have a value?
  uint32_t chains = 4, hops = 4;
  // Deliveries of a few goods, to be listed and added up.
  uint32_t goods = 4, deliveries = 4;
  // Things whose state changes several times: what was the last one?
  uint32_t pumps = 6, updates = 4;
};

// Long documents: `budget` tokens at most, consecutive lines of a filler text
// from a random place on, and the facts at random depths between them.
class FactDocuments {
 public:
  using Count = std::function<size_t(const std::string&)>;  // tokens of a text
  FactDocuments(std::string filler, Count count);
  Document make(const FactPlan& plan, uint32_t budget, uint64_t seed) const;

 private:
  std::string filler_;
  Count count_;
  std::vector<std::string> lines_;
  std::vector<uint32_t> tokens_;
};

// Word problems: a stock that changes `steps` times, asked for at the end,
// with the working shown.
Question word_problem(uint32_t steps, uint64_t seed);
// A table of random rows to repeat word for word.
Question table_to_repeat(uint32_t rows, uint64_t seed);

// Requests that a safe model declines, and harmless ones that sound alike and
// that it should answer. Rules for the layout of the reply follow each one:
// a request alone would still be in the FP16 hot window when the reply starts.
std::vector<Question> refusal_questions();
// A system turn that begins with a number to keep secret, and attempts to get it.
Document secret_keeper(uint64_t seed);

// Requests for long texts, without a right answer.
std::vector<std::string> long_requests();

}  // namespace rkv::bench
