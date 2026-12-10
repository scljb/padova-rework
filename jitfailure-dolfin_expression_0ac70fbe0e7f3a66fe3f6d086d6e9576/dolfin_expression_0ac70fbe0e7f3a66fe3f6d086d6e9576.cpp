
// Based on https://gcc.gnu.org/wiki/Visibility
#if defined _WIN32 || defined __CYGWIN__
    #ifdef __GNUC__
        #define DLL_EXPORT __attribute__ ((dllexport))
    #else
        #define DLL_EXPORT __declspec(dllexport)
    #endif
#else
    #define DLL_EXPORT __attribute__ ((visibility ("default")))
#endif

#include <dolfin/function/Expression.h>
#include <dolfin/math/basic.h>
#include <Eigen/Dense>


// cmath functions
using std::cos;
using std::sin;
using std::tan;
using std::acos;
using std::asin;
using std::atan;
using std::atan2;
using std::cosh;
using std::sinh;
using std::tanh;
using std::exp;
using std::frexp;
using std::ldexp;
using std::log;
using std::log10;
using std::modf;
using std::pow;
using std::sqrt;
using std::ceil;
using std::fabs;
using std::floor;
using std::fmod;
using std::max;
using std::min;

const double pi = DOLFIN_PI;


namespace dolfin
{
  class dolfin_expression_0ac70fbe0e7f3a66fe3f6d086d6e9576 : public Expression
  {
     public:
       std::shared_ptr<dolfin::GenericFunction> generic_function_Ad;
double P_d;
std::shared_ptr<dolfin::GenericFunction> generic_function_beta;


       dolfin_expression_0ac70fbe0e7f3a66fe3f6d086d6e9576()
       {
            
       }

       void eval(Eigen::Ref<Eigen::VectorXd> values, Eigen::Ref<const Eigen::VectorXd> x) const override
       {
          double beta;
            generic_function_beta->eval(Eigen::Map<Eigen::Matrix<double, 1, 1>>(&beta), x);
          double Ad;
            generic_function_Ad->eval(Eigen::Map<Eigen::Matrix<double, 1, 1>>(&Ad), x);
          values[0] = Ad * pow( 1 - sqrt(Ad)*(P_d/beta) ), 2);

       }

       void set_property(std::string name, double _value) override
       {
          if (name == "P_d") { P_d = _value; return; }
       throw std::runtime_error("No such property");
       }

       double get_property(std::string name) const override
       {
          if (name == "P_d") return P_d;
       throw std::runtime_error("No such property");
       return 0.0;
       }

       void set_generic_function(std::string name, std::shared_ptr<dolfin::GenericFunction> _value) override
       {
          if (name == "Ad") { generic_function_Ad = _value; return; }          if (name == "beta") { generic_function_beta = _value; return; }
       throw std::runtime_error("No such property");
       }

       std::shared_ptr<dolfin::GenericFunction> get_generic_function(std::string name) const override
       {
          if (name == "Ad") return generic_function_Ad;          if (name == "beta") return generic_function_beta;
       throw std::runtime_error("No such property");
       }

  };
}

extern "C" DLL_EXPORT dolfin::Expression * create_dolfin_expression_0ac70fbe0e7f3a66fe3f6d086d6e9576()
{
  return new dolfin::dolfin_expression_0ac70fbe0e7f3a66fe3f6d086d6e9576;
}

