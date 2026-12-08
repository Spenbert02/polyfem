#include "SumModel.hpp"
#include "MatParams.hpp"

#include <polyfem/utils/Logger.hpp>

#include <jse/jse.h>

#include <algorithm>
#include <cmath>

// #include <polyfem/basis/Basis.hpp>
// #include <polyfem/autogen/auto_elasticity_rhs.hpp>

// #include <igl/Timer.h>

namespace polyfem::assembler
{
	void SumModel::add_multimaterial(const int index, const json &params, const Units &units, const io::ResourceIO &resources)
	{
		assert(size() == 2 || size() == 3);
		if (params.count("models") == 0)
			return;

		auto models = params["models"];
		// Assembler::set_materials passes a list of materials once per element, with
		// MATERIAL_ELEMENT_INDEX, and a single material object once, as index 0 without it: that
		// one holds for every element.
		std::vector<std::string> &types = params.contains(MATERIAL_ELEMENT_INDEX) ? element_types_[index] : all_elements_types_;
		types.clear();

		for (const auto &model_params : models)
		{
			json model = model_params;
			if (params.contains(MATERIAL_ELEMENT_INDEX))
				model[MATERIAL_ELEMENT_INDEX] = params[MATERIAL_ELEMENT_INDEX];

			const std::string model_name = model["type"];
			if (assemblers_by_type_.find(model_name) == assemblers_by_type_.end())
			{
				const auto assembler = AssemblerUtils::make_assembler(model_name);
				assemblers_by_type_[model_name] = std::dynamic_pointer_cast<NLAssembler>(assembler);
				assert(assemblers_by_type_[model_name] != nullptr);
				assemblers_by_type_[model_name]->set_size(size());
			}
			assemblers_by_type_[model_name]->add_multimaterial(index, model, units, resources);
			types.push_back(model_name);
		}
	}

	const std::vector<std::string> *SumModel::find_models(const int el_id) const
	{
		const auto it = element_types_.find(el_id);
		if (it != element_types_.end())
			return &it->second;
		return all_elements_types_.empty() ? nullptr : &all_elements_types_;
	}

	const std::vector<std::string> &SumModel::models_of(const int el_id) const
	{
		const auto *models = find_models(el_id);
		if (models == nullptr || models->empty())
			log_and_throw_error("MaterialSum: no material models for element {}", el_id);
		return *models;
	}

	Eigen::Matrix<double, Eigen::Dynamic, 1, 0, 3, 1>
	SumModel::compute_rhs(const AutodiffHessianPt &pt) const
	{
		assert(pt.size() == size());
		Eigen::Matrix<double, Eigen::Dynamic, 1, 0, 3, 1> res;
		assert(false);

		return res;
	}

	Eigen::VectorXd
	SumModel::assemble_gradient(const NonLinearAssemblerData &data) const
	{
		const auto &model_names = models_of(data.vals.element_id);
		Eigen::VectorXd gradient = assemblers_by_type_.at(model_names[0])->assemble_gradient(data);
		for (size_t i = 1; i < model_names.size(); i++)
		{
			gradient += assemblers_by_type_.at(model_names[i])->assemble_gradient(data);
		}
		return gradient;
	}

	void SumModel::assemble_hessian(const NonLinearAssemblerData &data, LocalHessian &hessian) const
	{
		const auto &model_names = models_of(data.vals.element_id);
		assemblers_by_type_.at(model_names[0])->assemble_hessian(data, hessian);
		LocalHessian contribution;
		for (size_t i = 1; i < model_names.size(); ++i)
		{
			assemblers_by_type_.at(model_names[i])->assemble_hessian(data, contribution);
			hessian.visit([&](auto &H) {
				contribution.visit([&](const auto &term) { H += term; });
			});
		}
	}

	double SumModel::compute_energy(const NonLinearAssemblerData &data) const
	{
		const auto &model_names = models_of(data.vals.element_id);
		double energy = assemblers_by_type_.at(model_names[0])->compute_energy(data);
		for (size_t i = 1; i < model_names.size(); i++)
		{
			energy += assemblers_by_type_.at(model_names[i])->compute_energy(data);
		}
		return energy;
	}

	void SumModel::assign_stress_tensor(
		const OutputData &data,
		const int all_size,
		const ElasticityTensorType &type,
		Eigen::MatrixXd &all,
		const std::function<Eigen::MatrixXd(const Eigen::MatrixXd &)> &fun) const
	{
		const auto &model_names = models_of(data.el_id);

		if (type == ElasticityTensorType::F) // the same for every model
		{
			std::dynamic_pointer_cast<assembler::ElasticityAssembler>(assemblers_by_type_.at(model_names[0]))
				->assign_stress_tensor(data, all_size, type, all, fun);
			return;
		}

		// Sum the models' own tensors (energy densities) first, then apply fun to the sum: fun may
		// be nonlinear (compute_von_mises_stresses passes the von Mises stress), and
		// fun(a + b) != fun(a) + fun(b).
		const int n = size();
		const int raw_size = type == ElasticityTensorType::ENERGY ? 1 : n * n;
		const auto flatten = [raw_size](const Eigen::MatrixXd &m) {
			return Eigen::MatrixXd(Eigen::Map<const Eigen::MatrixXd>(m.data(), 1, raw_size));
		};
		Eigen::MatrixXd sum = Eigen::MatrixXd::Zero(data.local_pts.rows(), raw_size);
		Eigen::MatrixXd tmp;
		for (const auto &model : model_names)
		{
			std::dynamic_pointer_cast<assembler::ElasticityNLAssembler>(assemblers_by_type_.at(model))
				->assign_stress_tensor(data, raw_size, type, tmp, flatten);
			sum += tmp;
		}

		if (type == ElasticityTensorType::ENERGY) // as each model does: the energy density as is, no fun
		{
			all = sum;
			return;
		}

		all.resize(data.local_pts.rows(), all_size);
		for (Eigen::Index p = 0; p < sum.rows(); ++p)
		{
			if (sum.row(p).hasNaN()) // a model has no stress at this point
			{
				all.row(p).setConstant(std::nan(""));
				continue;
			}
			const Eigen::RowVectorXd flat = sum.row(p); // column-major n x n, as flatten wrote it
			all.row(p) = fun(Eigen::Map<const Eigen::MatrixXd>(flat.data(), n, n));
		}
	}

	void SumModel::compute_output_values(const OutputData &data,
										 std::vector<NamedMatrix> *scalar, std::vector<NamedMatrix> *tensor) const
	{
		if (!scalar && !tensor)
			return;
		// only the models listed for this element contribute (see add_multimaterial)
		const auto &model_names = models_of(data.el_id);
		assert(!model_names.empty());

		// The stresses and the energy density of a sum of models are the sums of the models' own; F
		// is the same for all. The von Mises stress is not additive: it is computed below from the
		// summed Cauchy stress, so the tensors are needed even when only the scalars are asked for.
		std::vector<NamedMatrix> sum, part;
		for (size_t i = 0; i < model_names.size(); ++i)
		{
			const auto material = std::dynamic_pointer_cast<ElasticityAssembler>(assemblers_by_type_.at(model_names[i]));
			material->compute_output_values(data, nullptr, i == 0 ? &sum : &part);
			if (i == 0)
				continue;
			assert(part.size() == sum.size());
			for (size_t k = 0; k < part.size(); ++k)
			{
				assert(part[k].first == sum[k].first);
				if (part[k].first != "F")
					sum[k].second += part[k].second;
			}
		}

		if (scalar)
		{
			const auto cauchy = std::find_if(sum.begin(), sum.end(), [](const NamedMatrix &m) { return m.first == "cauchy_stess"; });
			if (cauchy == sum.end())
				log_and_throw_error("MaterialSum: no Cauchy stress among the models' outputs");
			const int n = size();
			scalar->clear();
			scalar->emplace_back("von_mises", Eigen::MatrixXd(cauchy->second.rows(), 1));
			for (Eigen::Index p = 0; p < cauchy->second.rows(); ++p)
			{
				const Eigen::RowVectorXd flat = cauchy->second.row(p); // column-major n x n
				(*scalar)[0].second(p) = flat.hasNaN()
											 ? std::nan("")
											 : von_mises_stress_for_stress_tensor(Eigen::MatrixXd(Eigen::Map<const Eigen::MatrixXd>(flat.data(), n, n)));
			}
		}
		if (tensor)
			*tensor = std::move(sum);
	}

	std::map<std::string, Assembler::ParamFunc> SumModel::parameters() const
	{
		std::map<std::string, Assembler::ParamFunc> params;
		for (const auto &[model_name, a] : assemblers_by_type_)
		{
			for (const auto &[param_name, func] : a->parameters())
			{
				const std::string full_name = model_name + "/" + param_name;
				params[full_name] = [this, model_name, func](const RowVectorNd &uv, const RowVectorNd &p, double t, int e) {
					const auto *models = find_models(e);
					if (models == nullptr || std::find(models->begin(), models->end(), model_name) == models->end())
						return 0.0;
					return func(uv, p, t, e);
				};
			}
		}
		return params;
	}
} // namespace polyfem::assembler
