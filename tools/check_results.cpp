#include <opencv2/imgcodecs.hpp>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using std::string;
using Row = std::map<string, string>;
using Table = std::vector<Row>;

void require(bool ok, const string& message) {
    if (!ok) throw std::runtime_error(message);
}

// 本项目每条记录占一行，文件顺序等字段可能包含引号包围的逗号。
std::vector<string> fields(const string& line) {
    std::vector<string> out(1);
    bool quoted = false;
    for (char c : line) {
        if (c == '"') quoted = !quoted;
        else if (c == ',' && !quoted) out.emplace_back();
        else if (c != '\r') out.back() += c;
    }
    require(!quoted, "unclosed CSV quote");
    return out;
}

Table readTable(const string& path, int expected) {
    std::ifstream input(path);
    string line;
    require(bool(std::getline(input, line)), path);
    auto header = fields(line);
    Table rows;
    while (std::getline(input, line)) {
        auto f = fields(line);
        require(f.size() == header.size(), path + " line " + std::to_string(rows.size()+2));
        Row row;
        for (size_t i = 0; i < f.size(); ++i) row[header[i]] = f[i];
        rows.push_back(row);
    }
    require(int(rows.size()) == expected, path + " row count");
    return rows;
}

double number(const Row& row, const string& key) {
    const string& s = row.at(key);
    size_t used;
    double x = std::stod(s, &used);
    require(used == s.size() && std::isfinite(x), key);
    return x;
}

int main(int argc, char** argv) try {
    const string root = string(argc > 1 ? argv[1] : "results") + "/";
    std::ifstream manifest("tools/expected.txt");
    std::map<string, Table> tables;
    string file;
    int rows, images = 0;
    while (manifest >> rows >> file) {
        if (rows > 0) tables[file] = readTable(root + file, rows);
        else {
            require(!cv::imread(root + file, cv::IMREAD_UNCHANGED).empty(), file);
            ++images;
        }
    }
    require(images == 116 && tables.size() == 39, "incomplete tools/expected.txt");
    std::cout << "[PASS] " << images << " PNG files decoded, " << tables.size() << " CSV shapes checked\n";
    for (const auto& r : tables.at("q1_1/summary.csv"))
        require(std::abs(number(r,"max_abs")) < 1e-8, "Q1 separable convolution");
    for (const auto& r : tables.at("q1_conv_fft/summary.csv"))
        require(std::abs(number(r,"max_abs_dir_freq")) < 1e-8, "Q1 frequency convolution");
    int full = 0;
    for (const auto& r : tables.at("q1_2/summary.csv")) {
        if (r.at("case") != "a_full") continue;
        require(std::abs(number(r,"max_abs_err_vs_orig")) < 1e-8, "Q1 reconstruction");
        ++full;
    }
    require(full == 2, "Q1 full reconstruction count");

    // 从输出的二值图独立计算交并比，避免只检查 CSV 数值是否落在 [0,1]。
    for (const auto& r : tables.at("q2_1/summary.csv")) {
        double linked = number(r,"linked_weak");
        require(linked >= 0 && linked <= number(r,"weak") &&
                number(r,"strong") + linked == number(r,"edge_pixels"), "Q2 hysteresis count");
    }
    int comparisons = 0;
    for (const auto& r : tables.at("q2_2/summary.csv")) {
        string name = r.at("method");
        if (name != "self_canny_four" && name != "self_canny_interp") continue;
        string stem = root + "q2_2/" + r.at("image") + "_canny_";
        cv::Mat ref = cv::imread(stem + "cv.png", 0);
        cv::Mat own = cv::imread(stem + (name == "self_canny_four" ? "self.png" : "interp.png"), 0);
        ++comparisons;
        require(cv::countNonZero(own) == number(r,"edge_pixels"), stem + name + " pixel count");
        double iou = double(cv::countNonZero(own & ref)) / cv::countNonZero(own | ref);
        require(std::abs(iou - number(r,"iou")) < 1e-6, stem + name + " IoU");
    }
    require(comparisons == 4, "Q2 comparison count");
    for (const string name : {"sigma", "threshold"}) {
        for (const auto& r : tables.at("q2_3/" + name + "_summary.csv")) {
            double n = number(r,"edge_pixels"), fp = number(r,"fp_pixels"), fn = number(r,"fn_pixels");
            require(std::abs((n-fp)/(n+fn) - number(r,"iou")) < 1e-6, name + " IoU");
        }
    }
    for (const auto& r : tables.at("q3/homography_pairs.csv")) {
        double n = number(r,"ransac_inliers"), total = number(r,"input_refined_matches");
        require(n >= 4 && n <= total && std::abs(n/total - number(r,"inlier_ratio")) < 1e-6,
                "Q3 inlier ratio");
        require(number(r,"mean_reproj_err_px") <= 3, "Q3 reprojection error");
    }
    cv::Mat pano = cv::imread(root + "q3/panorama.png");
    std::map<string,string> canvas;
    for (const auto& r : tables.at("q3/canvas_summary.csv")) canvas[r.at("item")] = r.at("value");
    require(pano.cols == number(canvas,"canvas_width_px") && pano.rows == number(canvas,"canvas_height_px"),
            "Q3 panorama dimensions");
    std::cout << "[PASS] Q1 errors, Q2 IoU, Q3 geometry and canvas\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << '\n';
    return 1;
}
